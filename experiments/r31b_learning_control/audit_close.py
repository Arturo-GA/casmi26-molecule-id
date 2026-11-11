"""Audit and close the learning control without opening R31's evaluation answers."""
import sys,copy
from pathlib import Path
OUT=Path(__file__).resolve().parent;R31=OUT.parent/'r31_spectrum_structure_pilot';sys.path.insert(0,str(R31))
from utils import read,save,sha,h,utc,np,time
from train import setup,Data,BATCH
from model import Compatibility
from evaluate import metrics
import torch

@torch.inference_mode()
def main():
    start=time.monotonic();assert not (OUT/'closeout_manifest.json').exists();setup();data=Data()
    result=read(OUT/'results.json');assert len(result['models'])==6;frozen=read(OUT/'freeze.json');pins=0
    for path,digest in frozen['code'].items():assert sha(path)==digest;pins+=1
    for name,digest in read(R31/'run_freeze.json')['code'].items():assert sha(R31/name)==digest;pins+=1
    assert sha(R31/'prepared_manifest.json')==frozen['data_sha256'];assert sha(OUT/'pairs.json')==frozen['pairs_sha256']
    pairs=read(OUT/'pairs.json');part=data.parts['fit'];molecules=read(R31/'inputs/molecules.json')
    for p in pairs:
        a,b=p['a'],p['b'];assert a!=b and bool(part['hard'][a])==bool(part['hard'][b])==p['hard']
        x,y=molecules[part['molecule'][a]],molecules[part['molecule'][b]]
        assert x['formula']==y['formula'] and x['identity_group']!=y['identity_group']
    warmup_checks=0
    for seed in [31011,31012,31013]:
        a=read(OUT/f'history_fp32_original_{seed}.json');b=read(OUT/f'history_fp32_pairs_{seed}.json')
        for i in [0,1]:
            for k in ['train_loss','ce','mrr','top1_expected']:
                assert abs(a[i][k]-b[i][k])<1e-10,(seed,i,k,a[i][k],b[i][k]);warmup_checks+=1
    selections={'fit':np.array(sorted(data.hard.tolist(),key=lambda i:h('fit_audit:'+str(part['query'][i])))[:256]),
                'validation':np.arange(len(data.parts['validation']['query']))}
    detail={};cpu_error=0.;cpu_scores=0
    for rec in result['models']:
        path=OUT/rec['path'];assert sha(path)==rec['sha256'];pins+=1
        ck=torch.load(path,map_location='cpu',weights_only=True);model=Compatibility('graph').cuda();model.load_state_dict(ck['state_dict']);model.eval();name=f"{rec['arm']}_{rec['seed']}";detail[name]={}
        for role,indices in selections.items():
            original=data.parts[role];lookup={int(m):int(q) for m,q in zip(original['molecule'],original['query'])};swapped=original['query'].copy()
            for i in indices:
                rivals=[int(c) for c in original['candidates'][i] if c>=0 and c!=original['molecule'][i] and int(c) in lookup];assert rivals
                swapped[i]=lookup[rivals[0]]
            scores=[];counter=[];ce=0.
            for lo in range(0,len(indices),BATCH):
                ix=indices[lo:lo+BATCH];b=data.batch(role,ix);s=model(b)[0]
                if role=='validation' and lo==0:
                    cpu=copy.deepcopy(model).cpu();small={k:v[:2].cpu() for k,v in b.items()};expected=cpu(small)[0]
                    torch.testing.assert_close(s[:2].cpu(),expected,rtol=2e-4,atol=8e-5);cpu_error=max(cpu_error,float(abs(s[:2].cpu()-expected).max()));cpu_scores+=int(b['valid'][:2].sum());del cpu
                ce+=float(torch.nn.functional.cross_entropy(s,b['gold'],reduction='sum'));scores.append(s.cpu().numpy())
                data.parts[role]=dict(original,query=swapped);counter.append(model(data.batch(role,ix))[0].cpu().numpy());data.parts[role]=original
            arrays=[np.concatenate(scores),np.concatenate(counter)];stats=[]
            for values in arrays:
                terms=np.array([metrics(s,int(g),v>=0) for s,g,v in zip(values,original['gold'][indices],original['candidates'][indices])])
                stats.append(dict(mrr=float(terms[:,0].mean()),top1_expected=float(terms[:,1].sum())))
            for k in ['mrr','top1_expected']:assert abs(stats[0][k]-rec['after'][role][k])<1e-10
            assert abs(ce/len(indices)-rec['after'][role]['ce'])<1e-6
            detail[name][role]=dict(n=len(indices),ce=ce/len(indices),normal=stats[0],swapped=stats[1],delta_mrr_vs_swap=stats[0]['mrr']-stats[1]['mrr'])
        del model;torch.cuda.empty_cache()
    summary={}
    for arm in ['fp32_original','fp32_pairs']:
        summary[arm]={role:dict(n=len(ix),mrr=float(np.mean([detail[f'{arm}_{s}'][role]['normal']['mrr'] for s in [31011,31012,31013]])),
            top1_expected=float(np.mean([detail[f'{arm}_{s}'][role]['normal']['top1_expected'] for s in [31011,31012,31013]])),
            delta_mrr_vs_swap=float(np.mean([detail[f'{arm}_{s}'][role]['delta_mrr_vs_swap'] for s in [31011,31012,31013]]))) for role,ix in selections.items()}
    report=dict(status='PASS_FIT_VALIDATION_AUDIT',utc=utc(),seconds=time.monotonic()-start,pins=pins,real_pairs_checked=len(pairs),identical_warmup_metrics=warmup_checks,
        cpu_gpu_scores=cpu_scores,max_cpu_gpu_error=cpu_error,summary=summary,models=detail,evaluation128_read=False,confirmation_reserved_read=False)
    save(OUT/'audit.json',report)
    lines=['R31B — Controles de aprendizaje FP32 y pares equilibrados',utc(),'',
        'Seis modelos desde cero, arquitectura R31 intacta. Tres semillas por brazo.',
        f"Entrenamiento {result['seconds']:.1f}s, GPUmax{result['peak_gpu_gib']:.3f}GiB,CPU1.",
        f"Pares reales:dificiles{frozen['hard_pairs']},generales{frozen['general_pairs']};ambos miembros tienen espectro verdadero.",
        'FP32_original conserva el curriculo R31. FP32_pairs cambia tras dos epocas identicas',
        'a consultas reciprocas entre dos candidatas reales. Cambia muestreo/balance/tamano',
        'de pool conjuntamente;no atribuir diferencias solo a un factor.',
        '', 'Promedios de las3semillas;no ensemble:', 'Brazo | fit dificil256 Top1/MRR | validacion141 Top1/MRR | deltaMRRvalidacion frente a espectro intercambiado']
    for arm,s in summary.items():lines.append(f"{arm} | {s['fit']['top1_expected']:.3f}/{s['fit']['mrr']:.6f} | {s['validation']['top1_expected']:.3f}/{s['validation']['mrr']:.6f} | {s['validation']['delta_mrr_vs_swap']:+.6f}")
    lines+=['', 'Los141casos de validacion seleccionan checkpoints:estos resultados son desarrollo,',
        'no confirmacion de generalizacion. No se volvieron a puntuar los128de evaluacionR31.',
        'No nuevos candidatos, no generacion ni resultado de la base completa/Kaggle.',
        'R27fold0/R21R22sinabrir;sinKaggle/submissions/NIST/modificacionesRSNA.',
        '',f"Auditoria:{pins}pines,{len(pairs)}pares,{warmup_checks}metricas dewarmup identicas;CPU/GPU{cpu_scores}scores,error{cpu_error:.3g}.",
        'Checkpoints y las6evaluaciones fit/validacion reproducidos;control de espectros intercambiados conservado.', '']
    (OUT/'RESULTS.txt').write_text('\n'.join(lines),encoding='utf-8')
    state=read(OUT/'state.json');state.update(status='COMPLETE_AUDITED_DIAGNOSTIC_ONLY',closed_utc=utc(),active_process=False);save(OUT/'state.json',state)
    entry=f"\n\n{utc()} R31B COMPLETE AUDITED DIAGNOSTIC ONLY:6FP32graphmodels,{result['seconds']:.1f}sGPU,{result['peak_gpu_gib']:.3f}GiB,CPU1. Same16epbudget,first2epochs matchedexactly. FP32originalfitTop1{summary['fp32_original']['fit']['top1_expected']:.2f}/256,val{summary['fp32_original']['validation']['top1_expected']:.2f}/141;FP32pairsfit{summary['fp32_pairs']['fit']['top1_expected']:.2f},val{summary['fp32_pairs']['validation']['top1_expected']:.2f}. Validation chooses checkpoints,notconfirmation. R31evaluation128NOTrescored. All realpairs/pins/warmup/replay/CPU-GPUauditPASS;noKaggle/submission/R27fold0/R21R22. No activecontrolprocess. SeeR31B/RESULTS.txt.\n"
    for p in [R31.parents[1]/'experiments/STATUS.txt',R31.parents[1]/'CLAUDE.md']:
        with p.open('a',encoding='utf-8') as f:f.write(entry)
    files=['PROTOCOL.txt','run.py','pairs.json','freeze.json','results.json','audit.json','RESULTS.txt','state.json','audit_close.py']
    save(OUT/'closeout_manifest.json',dict(status=state['status'],utc=utc(),files={n:sha(OUT/n) for n in files},evaluation128_read=False))
    print(json.dumps({k:v for k,v in report.items() if k!='models'},indent=2),flush=True)

if __name__=='__main__':main()

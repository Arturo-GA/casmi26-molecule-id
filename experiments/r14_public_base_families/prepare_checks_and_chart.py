"""Read-only analysis of completed R13 panels; no new tuning or training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import ctypes, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R13=ROOT/'experiments/r13_molecular_families_local_gpu';R6=ROOT/'experiments/r6_multiview_transfer_gpu'
sys.path.insert(0,str(HERE/'upload'))
from family_rank import fuse

def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def cluster_interval(correct,groups):
    if len(correct)==0:return [None,None]
    _,ix=np.unique(groups,return_inverse=True);n=np.bincount(ix);v=np.bincount(ix,weights=correct)
    rng=np.random.default_rng(14101);means=[]
    for _ in range(1000):
        sample=rng.integers(0,len(n),len(n));means.append(float(v[sample].sum()/n[sample].sum()))
    return np.quantile(means,[.025,.975]).tolist()

def main():
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
    out=HERE/'checks';out.mkdir(exist_ok=True)
    # Functional changes carry ranking and submission risk; exercise real invariants.
    candidates=[str(i) for i in range(25)];scores=np.arange(25,dtype=float);support=np.ones(25,bool)
    for weight in (0.,.05,.2,1.):
        result=fuse(candidates,scores,support,weight)
        assert sorted(result)==sorted(candidates)
        assert fuse(candidates,scores,support,weight,True)==candidates
    assert fuse(candidates,scores,support,0)==candidates
    assert fuse(candidates,np.ones(25),support,.05)==candidates
    support[[3,6,20]]=False;result=fuse(candidates,scores,support,.2)
    assert all(result[i]==candidates[i] for i in (3,6,20))
    assert fuse(candidates,scores,support,.05)[0]==candidates[0]
    assert fuse(candidates,scores,support,.05)!=candidates,'Expected an actual tail change'
    rows=json.loads((R13/'results/evaluation_rows.json').read_text())
    panel=json.loads((R6/'upload/panel.json').read_text());molecules=json.loads((R6/'upload/molecules.json').read_text())
    with np.load(R13/'results/ranking_layout.npz') as z:layout={k:z[k] for k in z.files}
    evals=[]
    for seed in (8601,8602,8603):
        with np.load(R13/f'results/evaluation_{seed}.npz') as z:evals.append({k:z[k] for k in ('qids','offsets','families_ranks','families_scores','baseline_ranks')})
    qids=evals[0]['qids'];offsets=evals[0]['offsets'];lookup={int(q):i for i,q in enumerate(layout['qids'])}
    cids=np.concatenate([layout['cids'][layout['offsets'][lookup[int(q)]]:layout['offsets'][lookup[int(q)]+1]] for q in qids])
    with np.load(R6/'upload/arrays.npz') as z:
        truth=z['truth'][qids];assert (truth>=0).all()
        # Real inference fixture; expected scores remain outside deployment payload.
        chosen=np.r_[np.arange(4),np.flatnonzero(np.array([r['source']!='enveda-180' for r in rows]))[:4]]
        fixture=out/'gpu';fixture.mkdir(exist_ok=True)
        chunks=[cids[offsets[i]:offsets[i+1]] for i in chosen]
        flat=np.concatenate(chunks);unique,inv=np.unique(flat,return_inverse=True)
        np.savez_compressed(fixture/'inference_arrays.npz',spectra=z['spectra'][qids[chosen]],metadata=z['metadata'][qids[chosen]],
            view_valid=z['view_valid'][qids[chosen]],offsets=np.r_[0,np.cumsum([len(x) for x in chunks])],
            cids=inv,fp_bits=z['fp_bits'][unique],supported=np.ones(len(unique),bool))
    expected=[]
    for seed in (8601,8602,8603):
        with np.load(R13/f'results/scores_{seed}.npz') as z:
            expected.append(np.concatenate([z['families'][layout['offsets'][lookup[int(qids[i])]]:layout['offsets'][lookup[int(qids[i])]+1]] for i in chosen]))
    np.save(out/'expected_gpu_scores.npy',np.stack(expected))
    predictions=np.array([[int(np.argmax(e['families_scores'][lo:hi])) for lo,hi in zip(offsets[:-1],offsets[1:])] for e in evals])
    agreement=np.array([max(np.unique(predictions[:,i],return_counts=True)[1]) for i in range(len(qids))])
    sources=np.array([r['source'] for r in rows]);groups=np.array([r['scaffold'] for r in rows])
    details=[];all_seeds=[]
    for si,seed in enumerate((8601,8602,8603)):
        ranks=evals[si]['families_ranks'];correct=ranks==1
        # Conservative ties in R13; deterministic argmax can only be more optimistic.
        assert not np.any(correct & (predictions[si]!=truth))
        formula_match=np.array([molecules[int(cids[offsets[i]+predictions[si,i]])]['formula']==r['formula'] for i,r in enumerate(rows)])
        slices=[]
        for name,mask in [('Enveda',sources=='enveda-180'),('Otras fuentes',sources!='enveda-180')]+[(s,sources==s) for s in sorted(set(sources)) if s!='enveda-180']:
            rr=ranks[mask];base=evals[si]['baseline_ranks'][mask]
            confidence=[]
            for agree,label in [(3,'Coinciden 3 modelos'),(2,'Coinciden 2 modelos'),(1,'Los 3 discrepan')]:
                m=mask&(agreement==agree);n=int(m.sum());hits=int(correct[m].sum())
                confidence.append(dict(group=label,n=n,hits=hits,rate=hits/n if n else None,interval=cluster_interval(correct[m],groups[m])))
            slices.append(dict(name=name,n=int(mask.sum()),counts=[int((rr==1).sum()),int(((rr>=2)&(rr<=5)).sum()),int(((rr>=6)&(rr<=25)).sum()),int((rr>25).sum())],
                top1=float((rr==1).mean()),recall25=float((rr<=25).mean()),mrr25=float(np.where(rr<=25,1/rr,0).mean()),
                baseline_mrr25=float(np.where(base<=25,1/base,0).mean()),
                wrong_top1_same_formula=int((mask&~correct&formula_match).sum()),wrong_top1_other_formula=int((mask&~correct&~formula_match).sum()),confidence=confidence))
        all_seeds.append(dict(seed=seed,panels=slices))
    for i,r in enumerate(rows):details.append(dict(key=r['key'],source=r['source'],formula=r['formula'],agreement=int(agreement[i]),ranks=[int(e['families_ranks'][i]) for e in evals]))
    chart=dict(date='2026-11-01',experiment='R13: R6 + R8 + familias',public_base='MIDX 0.479',
        public_integration_evaluated=False,counts=dict(measured_new_catalogued=1741,enveda=1000,other=741,reference_covered=None,out_of_catalogue=None,hidden_test=None),
        outcomes=['Exacta en primer lugar','Correcta entre 2 y 5','Correcta entre 6 y 25','Fuera de los 25'],seeds=all_seeds,
        probability_method='Tasa observada por acuerdo de 3 modelos; IC95 bootstrap de scaffold, descriptivo. No probabilidad calibrada del test oculto.',
        limitations=['Panel exploratorio reutilizado; no confirmacion independiente.',
        'Todas las respuestas presentes en el catalogo y ventana de masa; no estima cobertura global.',
        'Una identidad por consulta; particiones excluyen identidad, formula y scaffold del entrenamiento R6.',
        '0.479 es un score publico reportado del notebook base; no porcentaje de acierto.',
        '117 etiquetas familiares se solapan y no son 117 grupos excluyentes.'])
    save(HERE/'molecule_coverage_data.json',chart);save(HERE/'molecule_diagnostics.json',details)
    save(out/'functional_checks.json',dict(status='PASS',protected_exact=True,weight_zero_exact=True,auxiliary_ties_stable=True,
        unsupported_slots_fixed=True,nontrivial_tail_changes=True,chart_partition_sums_verified=all(sum(p['counts'])==p['n'] for s in all_seeds for p in s['panels']),
        fixture_queries=len(chosen),fixture_candidates=len(flat)))
    print(json.dumps(dict(checks=json.loads((out/'functional_checks.json').read_text()),chart=all_seeds[0]['panels'][:2]),indent=2))

if __name__=='__main__':main()

"""Blind packet -> individually authored decisions -> commitment -> scoring -> student data.

No automatic teacher and no function that fills choices or explanations.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,collections,csv,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823};H=1.00782503223
FEATURES=['coverage','quality','root_loss','nested_loss','cross_view','direct_fraction','water_fraction','ambiguity','assignment_truncation','window_truncation','retained_intensity','comparable_views']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def save(p,x,exclusive=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)

def verify_files(root,hashes):
    for name,d in hashes.items():assert sha(root/name)==d,'Committed file changed: '+name

def validate_decision(decision,packet):
    assert decision['case_id']==packet['case_id']
    allowed={c['candidate_id'] for c in packet['candidates']};ranking=decision['ranked_prefix']
    assert isinstance(ranking,list) and len(ranking)==min(3,len(allowed))
    assert len(set(ranking))==len(ranking) and set(ranking)<=allowed
    assert decision['individual_review'] is True and decision['labels_seen'] is False
    assert isinstance(decision['confidence'],(float,int)) and 0<=decision['confidence']<=1
    for key in ('evidence_summary','rival_comparison','counterevidence','uncertainty'):
        assert isinstance(decision[key],str) and len(decision[key].strip())>=25,key
    refs=decision['observations'];assert isinstance(refs,list) and len(refs)>=1
    for r in refs:
        assert r['candidate_id'] in allowed and r['view_id'] in {v['view_id'] for v in packet['views']}
        assert isinstance(r['observation'],str) and len(r['observation'].strip())>=20
    return ranking

def compact_support(masses,cuts,masks,mol,view):
    carriers=[AD[view['adduct']]] if view['adduct'] not in ('[M+Na]+','[M+NH4]+') else [AD['[M+H]+'],AD[view['adduct']]]
    records=[]
    for pi,peak in enumerate(view['peaks']):
        mz=peak['mz'];tol=max(.005,mz*5e-6);best=None;count=0
        for carrier in carriers:
            for dh in range(-2,4):
                target=mz-carrier-dh*H;lo=np.searchsorted(masses,target-tol,side='left');hi=np.searchsorted(masses,target+tol,side='right')
                count+=int(hi-lo)
                for j in range(lo,min(hi,lo+32)):
                    err=(masses[j]-target)/tol;quality=float(np.exp(-.5*err*err)*(1 if cuts[j]<=1 else .6)/(1+.25*abs(dh)))
                    candidate=(quality,-abs(dh),-int(cuts[j]),-j)
                    if best is None or candidate>best[0]:best=(candidate,j,carrier,dh,float(masses[j]+carrier+dh*H-mz))
        if best:
            _,j,carrier,dh,error=best;atoms=[a.GetIdx() for a in mol.GetAtoms() if int(masks[j])&(1<<a.GetIdx())]
            records.append(dict(peak_index=pi,mz=mz,intensity=peak['intensity'],matched_subgraph_atoms=atoms,cuts=int(cuts[j]),hydrogen_shift=dh,carrier_mass=carrier,error_da=error,quality=best[0][0],possible_assignments=count))
    return records

def pack(outputs):
    """This command has no answer/mask/exclusion read path."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors,rdMolDescriptors
    outputs=Path(outputs).resolve();complete=read(outputs/'pipeline_complete.json');assert complete['status']=='BASELINE_AND_EVIDENCE_READY'
    assert read(outputs/'r10_baseline_integrity.json')['status']=='PASS';assert not (HERE/'packet_manifest.json').exists()
    work=outputs/'teacher_features';index=read(work/'bundle_index.json');z=np.load(work/'bundle_features.npz');fr=np.load(work/'inputs/fragments.npz');moldata=read(work/'inputs/molecules.json');mi={m['smiles']:i for i,m in enumerate(moldata)}
    raw=collections.defaultdict(list)
    for r in pq.read_table(HERE/'upload/queries.parquet',use_threads=False).to_pylist():raw[r['molecule_id']].append(r)
    model_evidence={}
    allowed_evidence=['library_max','proxy_gl','ice','gl','main_rank','prefusion_rank','engine2_rank','pubchem_rank','neural_ok','neural_cos','neural_fp','neural_score','neural_std','n_spectra','n_adducts']
    for r in pq.read_table(outputs/'neural_candidate_features.parquet',use_threads=False).to_pylist():
        model_evidence[(str(r['molecule_id']),r['metric_key'])]={k:(None if isinstance(r.get(k),float) and not np.isfinite(r[k]) else r.get(k)) for k in allowed_evidence}
    with (outputs/'r23_baseline.csv').open(encoding='utf-8',newline='') as f:base={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(f)}
    assert set(base)==set(read(HERE/'query_ids.json')) and len(base)==100
    paths=[];baseline={}
    for qi,q in enumerate(index):
        mid=q['molecule_id'];assert q['smiles']==base[mid];views=[]
        for vi,v in enumerate(q['views'],1):
            views.append(dict(view_id=f'V{vi}',adduct=v['adduct'],precursor_mz=v['precursor'],energy_ev=v['energy'],peaks=[dict(mz=float(mz),intensity=float(amp)) for mz,amp in zip(v['mz'],v['amplitude'])]))
        cs=[]
        for j,s in enumerate(base[mid]):
            m=moldata[mi[s]];molecule=Chem.MolFromSmiles(m.get('canonical',s));mass=float(Descriptors.ExactMolWt(molecule));lo,hi=fr['offsets'][mi[s]:mi[s]+2]
            evidence=[]
            if m['supported']:
                for v in views:evidence.append(dict(view_id=v['view_id'],assignments=compact_support(fr['mass'][lo:hi],fr['cuts'][lo:hi],fr['mask'][lo:hi],molecule,v)))
            key=metric_key(s)
            cs.append(dict(candidate_id=f'C{j+1:02d}',baseline_rank=j+1,smiles=s,canonical_atom_order=m.get('canonical',s),metric_key=key,candidate_formula=rdMolDescriptors.CalcMolFormula(molecule),candidate_mass=mass,precursor_ppm=[(mass-(v['precursor_mz']-AD[v['adduct']]))/(v['precursor_mz']-AD[v['adduct']])*1e6 for v in views],graph_supported=m['supported'],graph_limit=m.get('reason'),public_model_evidence=model_evidence.get((mid,key)),features=dict(zip(FEATURES,map(float,z['features'][qi,j]))),peak_support=evidence))
        packet=dict(case_id=mid,candidates=cs,views=views,raw_spectra=raw[mid],baseline_order=[c['candidate_id'] for c in cs],warnings=['Candidate formulas only; unknown target formula.','Graph matches allow hydrogen shifts and two cuts; compatibility is not proof of a fragmentation mechanism.','Confidence is subjective, not a calibrated probability.','Public final neural weights saw Enveda training identities. This is an incremental teacher test with spectral references removed.'])
        p=HERE/'teacher/dossiers'/f'{mid}.json';save(p,packet,True);paths.append(p);baseline[mid]=packet['baseline_order']
    assert len(paths)==100
    save(HERE/'teacher/baseline_order.json',baseline,True);paths.append(HERE/'teacher/baseline_order.json')
    save(HERE/'packet_manifest.json',dict(status='BLIND_PACKETS_READY',created_utc=utc(),queries=100,labels_opened=False,hashes={str(p.relative_to(HERE)):sha(p) for p in paths},outputs_baseline_sha256=sha(outputs/'r23_baseline.csv'),builder_sha256=sha(__file__)),True)
    print('100 blind packets ready; no decisions or answer access performed')

def freeze():
    assert not (HERE/'evaluation.json').exists();manifest=read(HERE/'packet_manifest.json');verify_files(HERE,manifest['hashes']);ids=read(HERE/'query_ids.json');orders={};paths=[]
    for mid in ids:
        packet=read(HERE/'teacher/dossiers'/f'{mid}.json');path=HERE/'teacher/decisions'/f'{mid}.json';decision=read(path);prefix=validate_decision(decision,packet)
        orders[mid]=prefix+[c for c in packet['baseline_order'] if c not in prefix];paths.append(path)
    assert len(orders)==100
    save(HERE/'teacher/final_rankings.json',orders,True);paths.append(HERE/'teacher/final_rankings.json')
    result=dict(status='100_INDIVIDUAL_DECISIONS_FROZEN',frozen_utc=utc(),queries=100,packet_manifest_sha256=sha(HERE/'packet_manifest.json'),preparation_audit_sha256=sha(HERE/'preparation_audit.json'),harness_sha256=sha(__file__),answer_commitment=read(HERE/'preparation_audit.json')['answer_commitment'],hashes={str(p.relative_to(HERE)):sha(p) for p in paths},labels_opened_before_freeze=False)
    save(HERE/'teacher/final_freeze.json',result,True);print('100 individual decisions committed before answer access')

def metrics(ranks):
    r=np.asarray(ranks);return dict(top1=int((r==1).sum()),top3=int(((r>0)&(r<=3)).sum()),mrr25=float(np.where(r>0,1/np.maximum(1,r),0).mean()),recall25=int((r>0).sum()))

def evaluate():
    freeze=read(HERE/'teacher/final_freeze.json');assert freeze['status']=='100_INDIVIDUAL_DECISIONS_FROZEN';assert sha(__file__)==freeze['harness_sha256'];verify_files(HERE,freeze['hashes'])
    assert sha(HERE/'packet_manifest.json')==freeze['packet_manifest_sha256'];verify_files(HERE,read(HERE/'packet_manifest.json')['hashes'])
    assert sha(HERE/'preparation_audit.json')==freeze['preparation_audit_sha256'];assert sha(HERE/'sealed/answer_key.json')==freeze['answer_commitment']
    assert not (HERE/'evaluation.json').exists()
    save(HERE/'unblind_receipt.json',dict(opened_utc=utc(),freeze_sha256=sha(HERE/'teacher/final_freeze.json')),True)
    # First scoring answer access in this harness, necessarily after all 100 frozen choices.
    answers=read(HERE/'sealed/answer_key.json');rankings=read(HERE/'teacher/final_rankings.json');rows=[]
    for mid in read(HERE/'query_ids.json'):
        packet=read(HERE/'teacher/dossiers'/f'{mid}.json');keys={c['candidate_id']:c['metric_key'] for c in packet['candidates']};true=answers[mid]['key']
        def rank(order):return next((i for i,c in enumerate(order,1) if keys[c]==true),0)
        rb,rt=rank(packet['baseline_order']),rank(rankings[mid]);decision=read(HERE/'teacher/decisions'/f'{mid}.json')
        rows.append(dict(case_id=mid,baseline_rank=rb,teacher_rank=rt,corrected=rb!=1 and rt==1,damaged=rb==1 and rt!=1,confidence=decision['confidence'],scaffold=answers[mid]['scaffold']))
    b=np.array([r['baseline_rank'] for r in rows]);t=np.array([r['teacher_rank'] for r in rows]);d=np.where(t>0,1/np.maximum(1,t),0)-np.where(b>0,1/np.maximum(1,b),0)
    rng=np.random.default_rng(23001);individual=np.array([d[rng.integers(0,100,100)].mean() for _ in range(10000)])
    groups={s:np.array([i for i,r in enumerate(rows) if r['scaffold']==s]) for s in {r['scaffold'] for r in rows}};group_ids=sorted(groups);cluster=[]
    for _ in range(10000):cluster.append(d[np.concatenate([groups[group_ids[i]] for i in rng.integers(0,len(groups),len(groups))])].mean())
    ci=np.quantile(individual,[.025,.975]).tolist();cisc=np.quantile(cluster,[.025,.975]).tolist();bm,tm=metrics(b),metrics(t);damaged=sum(r['damaged'] for r in rows)
    result=dict(status='COMPLETE_PAIRED_TEACHER_PILOT',n=100,baseline=bm,teacher=tm,delta_mrr25=float(d.mean()),ci95_identity=ci,ci95_scaffold=cisc,corrected=sum(r['corrected'] for r in rows),damaged=damaged,signal_gate_pass=ci[0]>0 and cisc[0]>0 and tm['top1']>bm['top1'] and damaged<=5,manual_scope='Top1/Top3 individual; MRR25 manual prefix plus frozen automatic tail',limitation='Enveda-180 incremental paired pilot; public pretrained exposure known; no hidden-test or medal estimate',freeze_sha256=sha(HERE/'teacher/final_freeze.json'),scored_utc=utc())
    save(HERE/'post_unblind/per_case.json',rows,True);save(HERE/'evaluation.json',result,True);print(json.dumps(result,indent=2))

def export_student():
    evaluation=read(HERE/'evaluation.json');assert evaluation['status']=='COMPLETE_PAIRED_TEACHER_PILOT';f=read(HERE/'teacher/final_freeze.json');verify_files(HERE,f['hashes'])
    answers=read(HERE/'sealed/answer_key.json');rows=[]
    for mid in read(HERE/'query_ids.json'):
        packet=read(HERE/'teacher/dossiers'/f'{mid}.json');decision=read(HERE/'teacher/decisions'/f'{mid}.json')
        rows.append(dict(case_id=mid,packet=packet,teacher=decision,target_key=answers[mid]['key'],usage='development_only; future student evaluation must use new identities and scaffolds'))
    save(HERE/'student/development_examples.json',rows,True)
    save(HERE/'student/export_manifest.json',dict(status='DEVELOPMENT_EXPORT_ONLY',n=100,evaluation_sha256=sha(HERE/'evaluation.json'),examples_sha256=sha(HERE/'student/development_examples.json'),training_started=False),True)
    print('100 teacher/student development examples exported; no training or reused-test claim')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['pack','freeze','evaluate','export-student']);ap.add_argument('--outputs');a=ap.parse_args()
    if a.command=='pack':assert a.outputs;pack(a.outputs)
    elif a.command=='freeze':freeze()
    elif a.command=='evaluate':evaluate()
    else:export_student()

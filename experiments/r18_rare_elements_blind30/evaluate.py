"""Unlock answers only after both independent prediction files pass integrity checks."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections,ctypes,hashlib,json,math,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def utc():return datetime.now(timezone.utc).isoformat()
assert not (HERE/'evaluation.json').exists(),'Do not replace evaluation'
cases=read(HERE/'phase_A_cases.json');bycase={c['case_id']:c for c in cases};mapping={m['case_id']:m for m in read(HERE/'work/case_mapping.json')}
assistance={m['case_id']:m for m in read(HERE/'work/model_assistance.json')};catalogue=read(HERE/'reservoir/catalogue.json')
predictions={};freeze={}
for phase in ('A','B'):
    f=read(HERE/f'freeze_{phase}.json');freeze[phase]=f
    assert sha(HERE/f'predictions_{phase}.json')==f['predictions_sha256']
    assert sha(HERE/'phase_A_cases.json')==f['cases_sha256']
    rows=read(HERE/f'predictions_{phase}.json');assert len(rows)==30 and {r['case_id'] for r in rows}==set(bycase)
    predictions[phase]={r['case_id']:r for r in rows}
    for r in rows:
        ids={m['candidate_id'] for m in bycase[r['case_id']]['candidates']};ranking=r['ranking']
        assert len(ranking)==min(25,len(ids)) and len(ranking)==len(set(ranking)) and set(ranking)<=ids
assert freeze['A']['utc']<freeze['B']['utc']
for rel,h in read(HERE/'selection_audit.json')['hashes'].items():assert sha(HERE/rel)==h
prep=read(HERE/'preparation_audit.json');assert sha(HERE/'sealed/answer_key.json')==prep['answer_key_sha256']
assert sha(HERE/'PROTOCOL.txt')==prep['protocol_sha256']
# Attribution controls preregistered in R18 protocol before selection or predictions.
addendum=dict(utc=utc(),reason='Controls preregistered in R18 PROTOCOL before selection/predictions. Primary comparison remains R13 seed8601/A/B. No label-dependent choices.',
    controls={'chemical_coverage':'Mean(one-cut intensity +0.6*two-cut-extra), randomized candidate-ID ties; exactly the already declared phase-A tail rule.',
              'three_seed_rrf':'Mean across three frozen models of 1/(3+rank); randomized candidate-ID ties. Diagnostic only, not a new trained model.'},
    predictions_A_sha256=freeze['A']['predictions_sha256'],predictions_B_sha256=freeze['B']['predictions_sha256'])
save(HERE/'analysis_addendum_before_unblind.json',addendum)
keys={};rankings={};key_checks=0;duplicates=[]
for c in cases:
    bid=c['case_id'];keys[bid]={}
    for m in c['candidates']:
        k=metric_key(m['smiles']);assert k and k==catalogue[m['smiles']]['key'],'Candidate metric-key cache mismatch'
        keys[bid][m['candidate_id']]=k;key_checks+=1
    duplicates.append(len(keys[bid])-len(set(keys[bid].values())))
    ranks={f'R13_{s["seed"]}':s['ranking'][:25] for s in assistance[bid]['models']}
    ranks.update({p:predictions[p][bid]['ranking'] for p in ('A','B')})
    def chemical(m):return sum(v['one_cut_intensity']+.6*v['two_cut_extra'] for v in m['chemical_evidence'])/len(m['chemical_evidence'])
    ranks['chemical_coverage']=[m['candidate_id'] for m in sorted(c['candidates'],key=lambda m:(-chemical(m),m['candidate_id']))][:25]
    rr={cid:sum(1/(4+s['ranking'].index(cid)) for s in assistance[bid]['models'])/3 for cid in keys[bid]}
    ranks['three_seed_rrf']=sorted(rr,key=lambda cid:(-rr[cid],cid))[:25]
    rankings[bid]=ranks
save(HERE/'fixed_control_rankings.json',rankings)
event=dict(utc=utc(),prerequisites='PASS',candidate_metric_key_checks=key_checks,duplicate_keys_in_pools=sum(duplicates),
    frozen_files={f'predictions_{p}.json':freeze[p]['predictions_sha256'] for p in ('A','B')},
    controls_sha256=sha(HERE/'fixed_control_rankings.json'),answer_key_sha256=prep['answer_key_sha256'],
    code_hashes={p.name:sha(p) for p in sorted(HERE.glob('*.py'))})
save(HERE/'unblind_event.json',event)
# FIRST answer access in the evaluation/interpretation stage.
answers=read(HERE/'sealed/answer_key.json')
rows=[]
for c in cases:
    bid=c['case_id'];ans=answers[mapping[bid]['query_id']];truth=metric_key(ans['smiles']);assert truth==ans['key']
    true_ids=[cid for cid,k in keys[bid].items() if k==truth];methods={}
    for name,ranking in rankings[bid].items():
        rank=next((i+1 for i,cid in enumerate(ranking) if keys[bid][cid]==truth),None)
        methods[name]=dict(top1=bool(rank==1),top3=bool(rank is not None and rank<=3),rank=rank,mrr25=1/rank if rank else 0.,prediction=ranking[0])
    rows.append(dict(case_id=bid,selection_stratum=c['selection_stratum'],source=ans['source'],true_candidate_ids=true_ids,
        true_smiles=ans['smiles'],true_formula=ans['formula'],true_key=truth,novelty=ans['novelty'],target_elements=ans['target_elements'],assigned_element=ans['assigned_element'],truth_in_pool=bool(true_ids),candidate_count=len(c['candidates']),
        methods=methods,confidence={p:predictions[p][bid]['confidence'] for p in ('A','B')},abstain={p:predictions[p][bid]['would_abstain_from_exact_identity'] for p in ('A','B')}))
def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]
names=list(rows[0]['methods']);metrics={}
for name in names:
    k=sum(r['methods'][name]['top1'] for r in rows);k3=sum(r['methods'][name]['top3'] for r in rows)
    metrics[name]=dict(n=30,correct_top1=k,accuracy_top1=k/30,correct_top3=k3,accuracy_top3=k3/30,
        mrr25=float(np.mean([r['methods'][name]['mrr25'] for r in rows])),top1_wilson95_descriptive=wilson(k,30))
comparisons={}
for new,old in [('A','R13_8601'),('B','R13_8601'),('B','A'),('A','chemical_coverage'),('B','three_seed_rrf')]:
    corrected=[r['case_id'] for r in rows if r['methods'][new]['top1'] and not r['methods'][old]['top1']]
    damaged=[r['case_id'] for r in rows if not r['methods'][new]['top1'] and r['methods'][old]['top1']]
    n=len(corrected)+len(damaged);b=min(len(corrected),len(damaged));p=min(1.,2*sum(math.comb(n,j) for j in range(b+1))/2**n) if n else 1.
    dif=np.array([r['methods'][new]['mrr25']-r['methods'][old]['mrr25'] for r in rows]);rng=np.random.default_rng(18109)
    means=dif[rng.integers(0,30,size=(20000,30))].mean(1)
    comparisons[new+'_vs_'+old]=dict(corrected=corrected,damaged=damaged,net_top1=len(corrected)-len(damaged),mrr25_difference=float(dif.mean()),
        mrr25_paired_bootstrap95_descriptive=np.quantile(means,[.025,.975]).tolist(),mcnemar_exact_descriptive_uncorrected=p)
confidence={}
for phase in ('A','B'):
    confidence[phase]={}
    for level in ('alta','media','baja'):
        rr=[r for r in rows if r['confidence'][phase]==level]
        confidence[phase][level]=dict(n=len(rr),correct_top1=sum(r['methods'][phase]['top1'] for r in rr))
result=dict(status='COMPLETE_AUDITED',utc=utc(),primary_comparator='R13_8601; NOT MIDX0.479',n=30,
    truth_absent_from_pool=[r['case_id'] for r in rows if not r['truth_in_pool']],metrics=metrics,comparisons=comparisons,
    confidence_descriptive_not_calibrated=confidence,source_counts=dict(collections.Counter(r['source'] for r in rows)),
    limits=['30 cases stratified by rare elements, not selected by model errors and not a representative hidden-test sample; one scaffold-relaxed Se diagnostic if usable.',
            'New identity/formula/scaffold exclusions apply to supervised R6/R13 queries; candidate structures are present in the catalogue.',
            'No comparison against MIDX0.479, no leaderboard estimate, no new training or Kaggle submission.',
            'A/B are a single assistant run with procedural blinding, not isolated expert replicates.',
            'Confidence labels are qualitative; intervals and tests are descriptive and selection-conditioned.'],cases=rows)
save(HERE/'evaluation.json',result)
assert all(sha(HERE/f'predictions_{p}.json')==freeze[p]['predictions_sha256'] for p in ('A','B'))
print(json.dumps({k:v for k,v in result.items() if k not in ('cases','limits')},ensure_ascii=False,indent=2))
for r in rows:print(r['case_id'],'truth',r['true_candidate_ids'],'R13/A/B ranks',[r['methods'][m]['rank'] for m in ('R13_8601','A','B')],'coverage/ensemble ranks',[r['methods'][m]['rank'] for m in ('chemical_coverage','three_seed_rrf')])

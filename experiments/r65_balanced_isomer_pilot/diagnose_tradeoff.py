"""Post-hoc descriptive failure diagnosis; no model or threshold selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

assert c.read(E/'REVIEW_AUDIT.json')['status']=='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'
assert not(E/'TRADEOFF_DIAGNOSIS.json').exists()
cases=pd.read_parquet(D/'cases.parquet');pairs=pd.read_parquet(D/'pairs.parquet')
frame=cases.merge(pairs.drop(columns=['qa','qb']),on='pair',validate='many_to_one').sort_values('case').reset_index(drop=True)
with np.load(E/'pair_scores.npz') as z:scores={k:z[k] for k in z.files}
def decompose(x):
    a=x[:,0,0]-x[:,0,1];b=x[:,1,1]-x[:,1,0]
    return (a+b)/2,(a-b)/2,((a>1e-6)&(b>1e-6))
records={}
for label,mask in dict(primary_shared_tims=(frame.setting=='shared')&frame.matched_tims,
                       close20=(frame.setting=='shared')&frame.matched_tims&(frame.tanimoto>=.65),
                       same_scaffold37=(frame.setting=='shared')&frame.matched_tims&frame.same_scaffold).items():
    s0,b0,ok0=decompose(scores['baseline'][mask])
    for name in ARMS:
        s1,b1,ok1=decompose(scores[name][mask]);lost=ok0&~ok1;won=~ok0&ok1
        records[f'{label}/{name}']=dict(n=len(s0),baseline_both=int(ok0.sum()),new_both=int(ok1.sum()),
            improved=int(won.sum()),lost=int(lost.sum()),
            lost_despite_larger_reciprocal_signal=int((lost&(s1>s0+1e-6)).sum()),
            lost_with_larger_absolute_asymmetry=int((lost&(abs(b1)>abs(b0)+1e-6)).sum()),
            average_reciprocal_signal_change=float((s1-s0).mean()),
            average_absolute_asymmetry_change=float((abs(b1)-abs(b0)).mean()))
backend=c.read(E/'BACKEND_FULL_AUDIT.json');sens={}
for panel in ('outer','external'):
    rows=[v for v in backend['query_differences'] if v['panel']==panel]
    sens[panel]=dict(n=len(rows),top1_order_changes=sum(v['top1_changed'] for v in rows),
                    top25_order_changes=sum(v['top25_order_changed'] for v in rows))
out=dict(utc=c.utc(),status='DESCRIPTIVE_POSTHOC_ONLY',records=records,backend_order_sensitivity=sens,
    scope='Known true pairs and previously observed development; asymmetry is pair-score bias, not proof of a structural prior mechanism',
    no_models_modified=True,no_parameter_or_checkpoint_search=True,no_reserve=True,
    results_sha256=c.sha(E/'RESULTS.json'),script_sha256=c.sha(Path(__file__)))
c.save(E/'TRADEOFF_DIAGNOSIS.json',out)
print(c.c.json.dumps(out),flush=True)

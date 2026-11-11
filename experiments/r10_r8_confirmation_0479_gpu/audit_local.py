"""Independent post-run audit; never modifies the frozen Kaggle outputs or selection."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
import collections,ctypes,csv,hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'output';PAY=HERE/'upload'
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
pa.set_cpu_count(1);sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
start=time.monotonic();assert not (HERE/'post_run_audit.json').exists()
pins=read(PAY/'launch_manifest.json');launch=read(HERE/'launch_state.json');identity=read(WORK/'r10_run_identity.json')
for name,digest in pins['files'].items():assert sha(PAY/name)==digest,name
assert identity['kernel_sha256']==launch['kernel_sha256']==sha(HERE/'kernel.py')
assert identity['input_manifest_sha256']==launch['input_manifest_sha256']==sha(PAY/'launch_manifest.json')
for name in ('launch_manifest.json','calibration_labels.json','confirmation_labels.json','panel_manifest.json','labels.json'):
    assert sha(PAY/name)==sha(WORK/'r10_payload'/name),name
integrity=read(WORK/'r10_baseline_integrity.json');selection=read(WORK/'r10_frozen_selection.json');metrics=read(WORK/'r10_metrics.json')
raw=read(WORK/'r10_ranked_predictions.json');per=read(WORK/'r10_per_query.json');complete=read(WORK/'r10_complete.json');inference=read(WORK/'r10_inference_audit.json')
assert sha(WORK/'r10_baseline_0479.csv')==integrity['baseline_sha256']
assert sha(WORK/'r10_frozen_selection.json')==metrics['selection_sha256']
assert sha(WORK/'r10_ranked_predictions.json')==selection['predictions_sha256']
assert sha(WORK/'r10_frozen_predictions.npz')==inference['predictions_sha256']
with (WORK/'r10_baseline_0479.csv').open(encoding='utf-8',newline='') as f:frame=list(csv.DictReader(f))
ids=[r['molecule_id'] for r in frame];base=[r['smiles'].split(';') for r in frame]
assert len(ids)==len(set(ids))==512 and ids==raw['ids']
pools=read(WORK/'r10_features/candidate_pools.json');molecules=read(WORK/'r10_features/molecules.json')
allsmiles=sorted(set(s for ss in pools.values() for s in ss));keys={}
assert rdBase.rdkitVersion=='2026.03.3'
for j,s in enumerate(allsmiles,1):
    keys[s]=metric_key(s)
    if j%5000==0:print('KEY AUDIT',j,'/',len(allsmiles),flush=True)
assert [[keys[s] for s in ss] for ss in base]==raw['baseline']
save(HERE/'post_run_candidate_keys.json',keys)
with np.load(WORK/'r10_frozen_predictions.npz') as z:a={k:z[k] for k in z.files}
nf=pq.read_table(WORK/'neural_candidate_features.parquet',columns=['molecule_id','library_max'],use_threads=False).to_pylist();library={}
for r in nf:library[r['molecule_id']]=max(library.get(r['molecule_id'],0.),float(r['library_max']))
def fuse_independent(candidates,scores,supported,w,protected):
    slots=[i for i,s in enumerate(supported) if s]
    if protected or w==0 or len(slots)<2:return candidates[:]
    order=sorted(slots,key=lambda i:(-float(scores[i]),i));ranks={i:j+1 for j,i in enumerate(order)}
    fused={i:(1-w)/(4+i)+w/(3+ranks[i]) for i in slots}
    ordered=sorted(slots,key=lambda i:(-fused[i],i));result=candidates[:]
    for target,source in zip(slots,ordered):result[target]=candidates[source]
    return result
cal={r['molecule_id']:r for r in read(PAY/'calibration_labels.json')};test={r['molecule_id']:r for r in read(PAY/'confirmation_labels.json')}
assert len(cal)==128 and len(test)==384 and not set(cal)&set(test) and set(ids)==set(cal)|set(test)
assert not {v['scaffold'] for v in cal.values()}&{v['scaffold'] for v in test.values()}
assert not {v['key'] for v in cal.values()}&{v['key'] for v in test.values()}
for v in [*cal.values(),*test.values()]:assert metric_key(v['smiles'])==v['key']
ranking_checks=0;seed_predictions={i:[] for i in range(3)};protected=[];same_formula_sizes=[];duplicates=0
for i,(mid,ss) in enumerate(zip(ids,base)):
    lookup={s:j for j,s in enumerate(pools[mid])};ix=a['offsets'][i]+np.array([lookup[s] for s in ss],dtype=np.int64)
    assert [molecules[k]['smiles'] for k in a['cids'][ix]]==ss
    support=a['supported'][a['cids'][ix]];protect=library.get(mid,0.)>=.9 or not bool(a['query_supported'][i]);protected.append(protect)
    assert raw['protected'][i]==protect
    scores={'r6':a['base'][:,ix].mean(0)}
    for arm_idx,arm in enumerate(('coverage','differential','scrambled')):scores[arm]=(a['base'][:,ix]+a['residual'][arm_idx][:,ix]).mean(0)
    for arm,values in scores.items():
        for w in selection['grid']:
            expected=[keys[s] for s in fuse_independent(ss,values,support,w,protect)]
            assert expected==raw['rankings'][arm][str(w)][i],(mid,arm,w);ranking_checks+=1
    for seed in range(3):
        values=a['base'][seed,ix]+a['residual'][1,seed,ix]
        seed_predictions[seed].append([keys[s] for s in fuse_independent(ss,values,support,selection['weights']['differential'],protect)])
    duplicates+=len(raw['baseline'][i])-len(set(raw['baseline'][i]))
def rr(ks,key):return next((1/(j+1) for j,k in enumerate(ks[:25]) if k==key),0.)
cal_indices=[i for i,m in enumerate(ids) if m in cal];test_indices=[i for i,m in enumerate(ids) if m in test]
for arm,grid in raw['rankings'].items():
    results={w:float(np.mean([rr(grid[str(w)][i],cal[ids[i]]['key']) for i in cal_indices])) for w in selection['grid']}
    assert max(selection['grid'],key=lambda w:results[w])==selection['weights'][arm]
    for w,v in results.items():assert abs(v-selection['calibration_mrr'][arm][str(w)])<1e-12
scores={'baseline':np.array([rr(raw['baseline'][i],test[ids[i]]['key']) for i in test_indices])}
for arm,w in selection['weights'].items():scores[arm]=np.array([rr(raw['rankings'][arm][str(w)][i],test[ids[i]]['key']) for i in test_indices])
for arm,v in scores.items():
    mm=metrics['metrics'][arm];assert abs(v.mean()-mm['mrr25'])<1e-12 and abs((v==1).mean()-mm['top1'])<1e-12 and abs((v>0).mean()-mm['recall25'])<1e-12
    assert np.array_equal(v>0,scores['baseline']>0)
per_map={r['molecule_id']:r for r in per};case_checks=0;union_missing=[];rescued_by_union=[]
for j,i in enumerate(test_indices):
    mid=ids[i];truth=test[mid]['key']
    for arm,v in scores.items():assert abs(per_map[mid][arm]-v[j])<1e-12;case_checks+=1
    allkeys={keys[s] for s in pools[mid]}
    if truth not in allkeys:union_missing.append(mid)
    elif scores['baseline'][j]==0:rescued_by_union.append(mid)
def bootstrap(delta,group):
    unique,ix=np.unique(group,return_inverse=True);n=np.bincount(ix);s=np.bincount(ix,weights=delta);rng=np.random.default_rng(10101)
    sample=rng.integers(0,len(unique),(5000,len(unique)));means=s[sample].sum(1)/n[sample].sum(1)
    return np.quantile(means,[.025,.975])
top1_changes={}
for other in ('baseline','coverage','scrambled','r6'):
    delta=scores['differential']-scores[other];saved=metrics['contrasts']['differential_minus_'+other]
    for group in ('scaffold','formula'):
        interval=bootstrap(delta,[test[ids[i]][group] for i in test_indices]);np.testing.assert_allclose(interval,saved[group]['ci95'],atol=1e-12,rtol=0)
    assert int((delta>0).sum())==saved['improved'] and int((delta<0).sum())==saved['worsened']
    top1_changes[other]=dict(corrected=int(((scores['differential']==1)&(scores[other]!=1)).sum()),damaged=int(((scores['differential']!=1)&(scores[other]==1)).sum()))
for seed in range(3):
    value=np.mean([rr(seed_predictions[seed][i],test[ids[i]]['key']) for i in test_indices])-scores['baseline'].mean()
    assert abs(value-metrics['seed_deltas'][seed])<1e-12
# Do not relax the preregistered gate after reading results. Separate rejection diagnostics from crashed engines.
stages={k:{kk:vv for kk,vv in v.items() if kk not in ('log_tail','tail')} for k,v in integrity['stages'].items()}
assert all(v['status']=='ok' and v.get('n_pred_fail',0)==0 and v.get('n_feat_fail',0)==0 for v in stages.values())
assert integrity['placeholder_rows']==integrity['main_errors']==0 and integrity['merge']['status']=='applied'
statistical_gate=metrics['contrasts']['differential_minus_baseline']['scaffold']['ci95'][0]>0 and metrics['contrasts']['differential_minus_coverage']['scaffold']['ci95'][0]>0 and min(metrics['seed_deltas'])>=0
assert not statistical_gate and metrics['status']=='CONFIRMATION_NOT_ESTABLISHED'
out=dict(status='PASS_AUDIT_HYPOTHESIS_NOT_ESTABLISHED',utc=datetime.now(timezone.utc).isoformat(),input_pins_verified=len(pins['files']),rdkit=rdBase.rdkitVersion,
    normalized_candidate_checks=len(keys),ranking_recalculations=ranking_checks,case_metric_checks=case_checks,selection_recomputed_on_calibration_only=True,all_seeds_and_bootstrap_recomputed=True,
    baseline_original_integrity=integrity['status'],baseline_flags=integrity['faults'],baseline_posthoc_diagnosis='Both optional engines report ok with zero prediction/feature failures; strict gate flags their rejected/unsupported candidate diagnostics. Original gate and outputs retained.',
    stages=stages,duplicate_metric_entries_in_baseline=duplicates,top1_changes=top1_changes,
    confirmation=dict(n=384,base_top1=int((scores['baseline']==1).sum()),differential_top1=int((scores['differential']==1).sum()),recall25=int((scores['baseline']>0).sum()),
        union_pool_retrieved=384-len(union_missing),missing_from_union=len(union_missing),present_in_union_but_not_top25=len(rescued_by_union),union_rescue_ids=rescued_by_union),
    statistical_gate_pass=False,adopt=False,seconds=time.monotonic()-start,
    artifact_hashes={str(p.relative_to(WORK)):sha(p) for p in WORK.rglob('*') if p.is_file() and p.suffix in ('.json','.npz','.csv','.parquet')})
save(HERE/'post_run_audit.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('artifact_hashes','stages')},indent=2))

"""Independent calculations on CLOSED R10/R23; no R21/R22 evaluation labels."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[n]='1'
import ast,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';R23=ROOT/'experiments/r23_teacher_student_enveda'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

# Execute only original deterministic rank functions, extracted without imports/CLI.
modules=ROOT/'experiments/r21_signal_confirmation_gpu_v2/diagnosis/public_modules'
namespace={'np':np}
for file,names in [('ranking.py',{'stable_rank','rrf_order'}),('consensus.py',{'leader_safe_order'})]:
    tree=ast.parse((modules/file).read_text())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.fix_missing_locations(ast.Module(body=funcs,type_ignores=[])),file,'exec'),namespace)

frame=pd.read_parquet(R10/'output/neural_candidate_features.parquet')
conf=read(R10/'output/r10_payload/confirmation_labels.json');truth={r['molecule_id']:r['key'] for r in conf}
ranked=read(R10/'output/r10_ranked_predictions.json');final=dict(zip(ranked['ids'],ranked['baseline']))
rows={}
def rr(keys,key):return next((1./(i+1) for i,k in enumerate(keys[:25]) if k==key),0.)
for mid,g in frame.groupby('molecule_id',sort=False):
    if mid not in truth:continue
    g=g.sort_values('baseline_rank',kind='stable');keys=g.metric_key.tolist();scores=g.neural_score.to_numpy()
    row={'final':rr(final[mid],truth[mid]),'frozen':rr(keys,truth[mid]),
         'neural':rr([keys[i] for i in np.argsort(-scores,kind='stable')],truth[mid]),
         'random_expected_mrr':sum(1./k for k in range(1,26))/25 if truth[mid] in keys else 0.,
         'random_expected_top1':1/25 if truth[mid] in keys else 0.}
    for name,w in [('v1',.25),('v2',.5),('custom',.75)]:
        order=namespace['leader_safe_order'](scores,.25,w);row[name]=rr([keys[i] for i in order],truth[mid])
    rows[mid]=row
assert len(rows)==384
summary={n:float(np.mean([r[n] for r in rows.values()])) for n in next(iter(rows.values()))}
rep=read(HERE/'replication/exp3_pretest_results.json')['panels']['confirmation_384']
for ours,theirs in [('final','final_0479'),('frozen','frozen_0465'),('neural','solo_neural'),('v1','v1_025_025_0466'),('v2','v2_025_050'),('custom','custom_025_075')]:
    assert abs(summary[ours]-rep[theirs]['mrr25'])<1e-14

# Cluster bootstrap implemented separately; tests neural versus random, not versus base.
by_scaffold={}
for row in conf:by_scaffold.setdefault(row['scaffold'],[]).append(rows[row['molecule_id']]['neural']-rows[row['molecule_id']]['random_expected_mrr'])
sums=np.array([sum(x) for x in by_scaffold.values()]);counts=np.array([len(x) for x in by_scaffold.values()]);rng=np.random.default_rng(22002);draws=[]
for _ in range(5000):
    sampled=rng.choice(len(sums),size=len(sums),replace=True);draws.append(float(sums[sampled].sum()/counts[sampled].sum()))

# Counterexample to a categorical claim: w_top=.25 can change the baseline leader.
test_scores=np.arange(25,dtype=float);test_scores[0]=-100;test_scores[1]=100
order=namespace['leader_safe_order'](test_scores,.25,.75)
assert int(order[0])==1
lib=pd.read_parquet(R23/'output/neural_candidate_features.parquet',columns=['molecule_id','library_max']).groupby('molecule_id').library_max.max()
external=read(HERE/'external/exp3_pretest/exp3_pretest_results.json')
report=dict(status='PASS_RECOMPUTED_CLOSED_PANEL',external_script_identical_result=external==read(HERE/'replication/exp3_pretest_results.json'),
            original_public_rank_functions_match=True,r10_metrics=summary,
            random_expected_top1_count=sum(r['random_expected_top1'] for r in rows.values()),
            neural_top1_count=sum(r['neural']==1 for r in rows.values()),
            neural_minus_random=dict(delta=summary['neural']-summary['random_expected_mrr'],ci95_scaffold=np.quantile(draws,[.025,.975]).tolist()),
            prior_removal=dict(improved=rep['sin_prior_documental']['improved'],worsened=rep['sin_prior_documental']['worsened']),
            leader_weight_025_counterexample=dict(baseline_leader_neural_rank=25,baseline_second_neural_rank=1,new_leader_original_rank=int(order[0])+1),
            r23_library_similarity_ge087=int((lib>=.87).sum()),r23_queries=len(lib),
            r23_alias_interpretation='High similarity alone does not prove an identity/salt alias; matched reference identities and structures are needed.',
            r10_isomer_error_counts=external['isomer_diagnostic_confirmation'],
            limits=['Post-hoc closed R10 panel; no model selected or submission changed.',
                    'Component-only rankings retain the final candidate pool and are not full engine ablations.',
                    'Prior removal is reconstructed; raw popularity assets were not recomputed.',
                    'R23 training exposure remains100/100 as already disclosed; no claim of unseen-backbone generalization.'],
            hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),modules/'ranking.py',modules/'consensus.py',HERE/'replication/exp3_pretest.py']})
(HERE/'independent_claims_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('hashes','r10_isomer_error_counts')},indent=2))

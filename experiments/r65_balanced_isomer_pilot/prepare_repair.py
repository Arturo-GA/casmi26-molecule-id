"""Preserve the failed outputs and pin a label-free numerical repair."""
import sys,ast,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *

assert not(E/'REPAIR_FREEZE.json').exists() and not(E/'RESULTS.json').exists()
assert c.read(E/'state.json')['stage']=='FAILED_INSPECT_NO_AUTORETRY'
assert c.read(E/'WEIGHT_AUDIT.json')['status']=='PASS_ALLOWED_PARAMETER_CHANGES'
diagnosis=c.read(E/'BACKEND_DIAGNOSIS.json')
assert max(v['fast_archive'] for v in diagnosis['records'])<2e-4
assert max(v['untrained_tail_replay'] for v in diagnosis['records'])<2e-4
assert max(v['slow_archive'] for v in diagnosis['records'])>2e-4
archive=E/'checks/failed_mixed_backend';archive.mkdir(parents=True,exist_ok=False)
saved={}
for name in ('state.json','stdout.log','stderr.log','outer_scores.npz','external_scores.npz','external_orders.npz','pair_scores.npz'):
    shutil.copy2(E/name,archive/name);saved[name]=c.sha(archive/name)
text=(E/'evaluatee.py').read_text()
start=text.index("    previous=c.read(C/'RESULTS.json')['reports']")
end=text.index('    comparisons={}',start)
replacement="""    # Identical model weights, recomputed under the same math backend as U.
    # Archive metrics are descriptive sensitivity, never a selection criterion.
    previous=c.read(C/'RESULTS.json')['reports']
    backend_metric_sensitivity={}
    for panel in ('outer4096','external_raw512','external_fused512'):
        for name,old in [('baseline','query_65065'),('frozen','frozen')]:
            backend_metric_sensitivity[f'{panel}/{name}']={m:reports[f'{panel}/{name}'][m]-previous[f'{panel}/{old}'][m] for m in ('mrr25','top1','recall25')}
    assert c.read(E/'BACKEND_FULL_AUDIT.json')['all_scientific_arms_same_math_backend']
    for n,h in c.read(E/'REPAIR_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
"""
text=text[:start]+replacement+text[end:]
text=text.replace("reports=reports,comparisons=comparisons,", "reports=reports,backend_metric_sensitivity=backend_metric_sensitivity,comparisons=comparisons,")
text=text.replace("'One fixed head initialization; observed development only'", "'Inference-only repair after historical fastpath mismatch; all arms now use the training math backend','One fixed head initialization; observed development only'")
(E/'evaluate_math.py').write_text(text,encoding='utf-8')
text=(E/'reviewe.py').read_text()
text=text.replace("    assert np.array_equal(new['baseline'],old['query_65065']) and np.array_equal(new['frozen'],old['frozen'])", "    assert c.read(E/'BACKEND_FULL_AUDIT.json')['all_scientific_arms_same_math_backend']\n    for n,h in c.read(E/'REPAIR_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n")
text=text.replace("    assert np.array_equal(pairs['baseline'],reference['query_65065']) and np.array_equal(pairs['prior'],reference['prior_65065'])", "    assert c.read(E/'SCORE_FREEZE.json')['backend']=='math_all_arms'")
text=text.replace('raw_baseline_reused_exact=True','raw_baseline_recomputed_same_weights_same_backend=True')
(E/'review_math.py').write_text(text,encoding='utf-8')
paths=['prepare_repair.py','infer_math.py','resume_evaluation.py','evaluate_math.py','review_math.py',
       'diagnose_backend.py','BACKEND_DIAGNOSIS.json','WEIGHT_AUDIT.json','TRAINING_COMPLETE.json']
pins={str((E/p).relative_to(c.ROOT)):c.sha(E/p) for p in paths}
for p in paths:
    if p.endswith('.py'):ast.parse((E/p).read_text(),filename=p)
for n,h in c.read(E/'TRAINING_COMPLETE.json')['files'].items():pins[str((E/n).relative_to(c.ROOT))]=h
c.save(E/'REPAIR_FREEZE.json',dict(utc=c.utc(),files=pins,failed_outputs=saved,
    cause='Historical fused-attention backend versus differentiable math backend, independently reproduced before labels',
    original_run_freeze_sha256=c.sha(E/'RUN_FREEZE.json'),training_repeated=False,
    change='Evaluate ALL arms with math backend and recompute unchanged baseline; replay historical fastpath independently under original tolerances',
    no_labels_joined_before_repair=True,no_threshold_relaxation=True,no_metric_gate_change=True,
    weights_endpoint_candidate_membership_unchanged=True))
print('REPAIR FROZEN, original training and failed outputs preserved',len(pins),flush=True)

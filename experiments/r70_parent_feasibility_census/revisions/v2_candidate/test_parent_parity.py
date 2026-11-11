"""Technical regression fixtures; no query answers, model weights or search."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import copy,hashlib,importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
from parent_parity import compare_parents
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module
old=load('r70_v1_tie_test',ROOT/'upload/census_runner.py')
new=load('r70_v2_tie_test',HERE/'census_runner.py')
cfg=SimpleNamespace(n_analog=100,gen_min_sim=.3,gen_n_analog=6,gen_tol_da=.004,ppm_win=10,gen_max_per_parent=60)
lib=SimpleNamespace(struct_mass=np.arange(100,dtype=float)+20,
    struct_key=np.array(['fixture'+str(i) for i in range(100)],object),
    struct_smiles=np.array(['CCO']*100,object))
scores=[.99-i*.005 for i in range(100)];scores[3]=scores[2]
analogs=[(i,scores[i],100.-float(lib.struct_mass[i]),False) for i in range(100)]
expected=dict(query_id='synthetic',target_mass=100.,analog_count=100,accepted_total_cap_reached=False,
    parents=[dict(sid=i,parent_rank=i+1,similarity=scores[i],delta_da=100.-float(lib.struct_mass[i]),
        tol_da=.004,matching_combos=1,parent_smiles='CCO',max_steps=2,max_per_parent=60) for i in range(6)])
class Allow:
    def forbidden(self,*args):return False
matching=lambda *a,**k:[('fixture',)]
tests=[]
baseline=old.census_query(analogs,100.,lib,cfg,matching,expected,Allow())
candidate=new.census_query(analogs,100.,lib,cfg,matching,expected,Allow())
assert candidate['historical_parity_mode']=='POSITIONAL_EXACT'
for key in baseline:
    assert candidate[key]==baseline[key],key
tests.append('exact_v1_parity_and_all_original_outputs_preserved')
swapped=list(analogs);swapped[2],swapped[3]=swapped[3],swapped[2]
try:old.census_query(swapped,100.,lib,cfg,matching,expected,Allow())
except AssertionError as exc:assert str(exc)=='Historical parent ordering changed'
else:raise AssertionError('v1 must reproduce the strict-order failure')
tie=new.census_query(swapped,100.,lib,cfg,matching,expected,Allow())
assert tie['historical_parity_mode']=='EXACT_SCORE_TIE_EQUIVALENT'
assert tie['historical_positional_parity'] is False and tie['historical_tie_equivalence'] is True
assert [r['sid'] for r in tie['analogs']]==[a[0] for a in swapped],'No resorting permitted'
tests.append('v1_failure_reproduced_on_internal_exact_tie_and_v2_labels_equivalence_without_resorting')
rows=[r for r in candidate['analogs'] if r['selected_original']]
tie_rows=[r for r in tie['analogs'] if r['selected_original']]
def reject(observed,historical,reason):
    try:compare_parents(observed,historical)
    except AssertionError as exc:
        message=str(exc);assert reason in message and 'observed_selected' in message and 'historical' in message
    else:raise AssertionError('Must reject: '+reason)
bad=copy.deepcopy(rows);bad[0],bad[1]=bad[1],bad[0]
reject(bad,expected,'permutation crosses');tests.append('non_tie_permutation_fatal_with_full_diagnostic')
bad=copy.deepcopy(tie_rows);bad[-1]['sid']=99
reject(bad,expected,'membership changed');tests.append('changed_membership_or_cutoff_fatal')
bad=copy.deepcopy(expected);bad['accepted_total_cap_reached']=True
reject(tie_rows,bad,'cap150');tests.append('tie_permutation_forbidden_under_cap150')
bad=copy.deepcopy(expected);bad['parents']=bad['parents'][:4];bad['accepted_total_cap_reached']=True
reject(tie_rows,bad,'all six');tests.append('tie_permutation_forbidden_for_short_historical_prefix')
for field,reason in [('similarity','similarity changed'),('delta_da','delta_da changed'),('tol_da','tol_da changed'),
    ('shift','shift differs'),('mass','parent mass changed'),('n_matching_combos','mass combinations changed'),
    ('parent_smiles','parent SMILES changed')]:
    bad=copy.deepcopy(rows)
    bad[0][field]=bad[0][field]+'C' if isinstance(bad[0][field],str) else bad[0][field]+.125
    reject(bad,expected,reason)
tests.append('exact_scores_shift_mass_delta_tolerance_combinations_and_smiles_enforced')
bad=copy.deepcopy(expected);bad['parents']=bad['parents'][:4];bad['accepted_total_cap_reached']=True
assert compare_parents(rows,bad)['historical_parity_mode']=='POSITIONAL_EXACT'
tests.append('unchanged_positional_early_cap_remains_valid')
# Read only the18 already exported query-neighbour diagnostics, never labels.
real=[json.loads(line) for line in (ROOT/'output_v1/r70_outputs/r70_analogs.jsonl').read_text().splitlines()]
historical={r['query_id']:r for r in json.loads((ROOT/'upload/expected_parents.json').read_text())['queries']}
verified=0
for record in real:
    actual=[r for r in record['analogs'] if r['selected_original']]
    result=compare_parents(actual,historical[record['query_id']]);assert result['historical_positional_parity']
    verified+=result['historical_parent_records_verified']
assert len(real)==18 and verified==106
tests.append('all_18_real_partial_queries_106_parent_records_preserve_positional_exactness')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=dict(status='PASS_R70_V2_CANDIDATE_REGRESSIONS',tests=tests,tests_count=len(tests),
    real_partial_queries_verified=18,real_partial_parent_records_verified=106,
    actual_failed_neighbors_available=False,tie_hypothesis_confirmed_on_failed_query=False,
    candidate_runner_sha256=sha(HERE/'census_runner.py'),parent_parity_sha256=sha(HERE/'parent_parity.py'),
    v1_runner_sha256=sha(ROOT/'upload/census_runner.py'),labels_loaded=False,models_loaded=False,gpu_used=False,
    remote_launch=False)
(HERE/'TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

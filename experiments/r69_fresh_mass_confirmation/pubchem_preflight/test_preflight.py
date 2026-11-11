"""Tiny synthetic CPU tests. No real query spectra, answers or model inference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import ast,base64,contextlib,hashlib,importlib.util,io,json,shutil,sys,types,uuid
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import rdBase
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

d=load('r69_cpu_diag_test',HERE/'diagnostic.py')
policy=load('r69_policy_test',ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py')
metric=load('metric_key',ROOT/'experiments/r69_fresh_mass_confirmation/upload/metric_key.py')
chem_path=ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py'
chem=load('r69_chem_test',chem_path)
assert rdBase.rdkitVersion=='2026.03.3'
BAD='CC1=C(C=C(C=C1)N)C(=O)NC2=CC=C(C=C2)Br=C'

class Mask:
    def __init__(self,*args):self.report={}
    def forbidden(self,s,raw_key=''):
        key=metric.metric_key(s);assert key,d.UNKEYABLE
        return s=='CCN'

passed=[]
r=d.inspect_candidate(BAD,Mask(),chem,metric)
assert d.policy_classification(r)==dict(parser_invalid_deferred=1,parser_valid_unkeyable=0,
  unhandled_unkeyable=0,coercion_fault=0,identity_disagreement=0)
assert d.policy_classification(d.inspect_candidate('*',Mask(),chem,metric))['parser_valid_unkeyable']==1
assert d.policy_classification(d.inspect_candidate(b'CCO',Mask(),chem,metric))['coercion_fault']==1
class Broken(Mask):
    def forbidden(self,*args):raise AssertionError('unrelated failure')
try:d.inspect_candidate('CCO',Broken(),chem,metric)
except AssertionError as e:assert str(e)=='unrelated failure'
else:raise AssertionError('Unexpected assertion was swallowed')
passed.append('real_parser_invalid_allowed_but_parseable_none_bytes_and_other_errors_block')

root=HERE/'checks'/('synthetic_'+uuid.uuid4().hex[:10]);root.mkdir(parents=True)
payload=root/'payload';payload.mkdir()
source=ROOT/'experiments/r69_fresh_mass_confirmation/upload'
for name in d.INPUT_NAMES:
    if name in ('public_0480.ipynb','metric_key.py'):shutil.copyfile(source/name,payload/name)
    else:(payload/name).write_text('{}')
query=pd.DataFrame([dict(molecule_id='FIXTURE_'+str(i%40),adduct='[M+H]+',precursor_mz=100+chem.PROTON)
  for i in range(137)])
pq.write_table(pa.Table.from_pandas(query,preserve_index=False),payload/'queries.parquet')
manifest=dict(experiment='R69_FRESH_MASS_CONFIRMATION',n_queries=40,n_spectra=137,labels_uploaded=False,
  query_truth_mapping_uploaded=False,files={n:d.sha(payload/n) for n in d.INPUT_NAMES})
(payload/'launch_manifest.json').write_text(json.dumps(manifest));d.PAYLOAD_SHA=d.sha(payload/'launch_manifest.json')
mounted=root/'input';ch=mounted/'casmi26-v3-models/code/casmi';ch.mkdir(parents=True)
shutil.copyfile(chem_path,ch/'chem.py')
mass=np.asarray([100.,100.,100.,100.0025],np.float64)
poolframe=pd.DataFrame(dict(mass=mass,smiles=['CCO','CCN','CCC','CCCC'],key=['fixture']*4))
pq.write_table(pa.Table.from_pandas(poolframe,preserve_index=False),mounted/'pool_meta.parquet')
values=['CCO',BAD,'CCN']

def make_store(name,strings):
    encoded=[s.encode() for s in strings];n=len(strings)
    return dict(name=name,mass=np.full(n,100.,np.float64),
      off=np.r_[0,np.cumsum([len(s) for s in encoded])].astype(np.int64),
      buf=np.frombuffer(b''.join(encoded),np.uint8),
      **{k:np.arange(n,dtype=np.float32) for k in ('ls','lp','sm','np','lotus','syn','src_observed')})
stores=[make_store('tier',values),make_store('delta_pc',[]),make_store('growth_pc',[])]
d.load_stores=lambda unused:(stores,[])
original_load=d.load
def controlled_load(name,path):
    global metric
    if name=='component_mask':return types.SimpleNamespace(RetrievalMask=Mask)
    module=original_load(name,path)
    if name=='metric_key':metric=module
    return module
d.load=controlled_load

def arguments(out,prior=None):
    return types.SimpleNamespace(payload=str(payload),policy=str(ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py'),
      input_root=str(mounted),output_root=str(out),max_seconds=6900,
      resume_report=str(prior) if prior else None,resume_sha256=d.sha(prior) if prior else None)

original_inspect=d.inspect_candidate
# Distinct fixture strings force work across windows without turning this into a model test.
# Stop after 8 committed windows via a deterministic monotonic clock. A completed window
# prints exactly once; time is changed immediately before window9 budget check.
clock={'t':0.};original_clock=d.time.monotonic;d.time.monotonic=lambda:clock['t']
original_signature=d.window_signature
calls={'n':0}
def stop_signature(*args):
    result=original_signature(*args);calls['n']+=1
    if calls['n']==9:clock['t']=6901.
    return result
d.window_signature=stop_signature
with contextlib.redirect_stdout(io.StringIO()):first=d.main(arguments(root/'first'))
d.window_signature=original_signature;d.time.monotonic=original_clock
assert first['status']=='INCOMPLETE_CPU_DIAGNOSIS' and first['completed_windows']==8
assert first['controlled_budget_stop'] and first['current_run_partial_rows']==0
assert not first['validation_gate_passed']
passed.append('budget_exhaustion_commits8_returns_normally_and_never_passes_gate')

prior=root/'first'/d.REPORT_NAME
pool=policy.load_pool_metadata(mounted/'pool_meta.parquet')
query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
groups=list(query.groupby('molecule_id',sort=False))
old,verified=d.validate_resume(prior,d.sha(prior),first['bindings'],groups,stores,pool)
assert len(verified)==8 and sum(v['identity_calls'] for v in verified)==0
mutations=[('binding',lambda: d.validate_resume(prior,d.sha(prior),{},groups,stores,pool)),
 ('report_hash',lambda: d.validate_resume(prior,'0'*64,first['bindings'],groups,stores,pool))]
for label,fn in mutations:
    try:fn()
    except AssertionError:pass
    else:raise AssertionError('Bad resume accepted '+label)
bad_checkpoint=json.loads(prior.read_text());bad_checkpoint['error']={'type':'RuntimeError'}
bad_path=root/'errored_checkpoint.json';bad_path.write_text(json.dumps(bad_checkpoint))
try:d.validate_resume(bad_path,d.sha(bad_path),first['bindings'],groups,stores,pool)
except AssertionError:pass
else:raise AssertionError('A runtime failure authorized continuation')
stores[0]['ls'][0]=77
try:d.validate_resume(prior,d.sha(prior),first['bindings'],groups,stores,pool)
except AssertionError:pass
else:raise AssertionError('Prior values changed without invalidating checkpoint')
stores[0]['ls'][0]=0
passed.append('resume_binds_all_sources_inputs_prior_values_completed_window_hashes_and_rejects_error_checkpoints')
with contextlib.redirect_stdout(io.StringIO()):second=d.main(arguments(root/'second',prior))
assert second['completed_windows']==40 and second['validation_gate_passed']
assert second['current_run_completed_indices']==list(range(8,40))
assert second['current_run_rows_inspected']==second['current_run_committed_rows']==96
assert second['cumulative_complete_window_totals']['rows']==120
assert second['cumulative_complete_window_totals']['parser_invalid_deferred']==40
assert second['scientific_policy_faults']==dict(parser_valid_unkeyable=0,unhandled_unkeyable=0,coercion_fault=0,identity_disagreement=0)
assert second['prior_completed_windows']==8 and len(second['prior_windows_verified_without_identity_calls'])==8
passed.append('resume_skips8_committed_windows_and_validates_remaining32_with_correct_cumulative_counts')

# Preserve a genuine partial window; only its attempted rows belong to current-run partial count.
clock['t']=0.;d.time.monotonic=lambda:clock['t']
def stop_after_one(*args):
    r=original_inspect(*args);clock['t']=6901.;return r
d.inspect_candidate=stop_after_one
with contextlib.redirect_stdout(io.StringIO()):partial=d.main(arguments(root/'partial'))
d.inspect_candidate=original_inspect;d.time.monotonic=original_clock
assert partial['completed_windows']==0 and partial['current_run_rows_inspected']==partial['current_run_partial_rows']==1
assert partial['current_run_committed_rows']==0
passed.append('partial_rows_are_run_rows_minus_run_committed_not_cumulative_history')

def explode(*args):raise RuntimeError('synthetic unexpected data error')
d.inspect_candidate=explode
try:
    with contextlib.redirect_stdout(io.StringIO()):d.main(arguments(root/'unexpected'))
except RuntimeError as e:assert str(e)=='synthetic unexpected data error'
else:raise AssertionError('Unrelated error became graceful exit')
d.inspect_candidate=original_inspect
failed=json.loads((root/'unexpected'/d.REPORT_NAME).read_text())
assert failed['error']['type']=='RuntimeError' and not failed['controlled_budget_stop'] and not failed['validation_gate_passed']
passed.append('unexpected_errors_save_checkpoint_then_propagate_nonzero')

# Main-pool fallback uses exactly the production helper and retains original indices.
receipts=[]
fakepool=(np.array([100.,100.0025]),np.array(['CCN','CCO']),np.array(['fixture','fixture']))
ids=policy.pool_reference_indices(*fakepool,100.,mask=Mask(),sink=receipts.append)
assert ids.tolist()==[1] and [r['ppm'] for r in receipts]==[10.,30.]
passed.append('main_pool_all_withdrawn10ppm_falls_back30ppm_with_original_pid')

report=dict(status='PASS_FOCUSED_CPU_PREFLIGHT_TESTS',tests=passed,fixture_only=True,
  actual_panel_loaded=False,models_loaded=False,gpu_used=False,answers_loaded=False,
  rdkit=rdBase.rdkitVersion,diagnostic_sha256=d.sha(HERE/'diagnostic.py'),test_sha256=d.sha(__file__),
  policy_sha256=d.sha(ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py'),fixture_directory=str(root))
(HERE/'checks/TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

"""Resume/parity tests on retained invented fixtures only."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pyarrow.parquet as pq
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
v1=load('test_v1_source',HERE/'pubchem_catalogue_preflight.py')
v2=load('test_v2_source',HERE/'pubchem_catalogue_preflight_v2.py')
metric=load('metric_key',HERE/'revisions/v2/upload/metric_key.py')
chem=load('test_chem_source',ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py')
class Mask:
    def forbidden(self,s):
        k=metric.metric_key(s);assert k,v2.UNKEYABLE
        return s=='CCO'
class ChemCounter:
    def __init__(self):self.calls=0
    def _rdkit(self):return chem._rdkit()
    def score_key(self,s):self.calls+=1;return chem.score_key(s)
mask=Mask();tests=[]
for s in ('CCC','CCO','*','C(C)(C)(C)(C)C',b'CCC',np.bytes_(b'CCC')):
    c1=ChemCounter();c2=ChemCounter()
    a=v1.inspect_candidate(s,mask,c1,metric);b=v2.inspect_candidate(s,mask,c2,metric)
    assert a==b,(repr(s),a,b)
    if type(s) is str:assert c1.calls==2 and c2.calls==1
tests.append('original_inspection_exact_parity_valid_invalid_dummy_bytes_and_numpy_bytes')
calls={}
def original(s,keep_stereo=False):
    calls[s]=calls.get(s,0)+1
    if s=='raise':raise ValueError('deliberate_identity_error')
    return None if s=='none' else 'known-key'
fake=SimpleNamespace(metric_key=original)
assert v2.install_metric_cache(fake) is original
for _ in range(2):assert fake.metric_key('none') is None
assert calls['none']==1
for _ in range(2):
    try:fake.metric_key('raise')
    except ValueError as e:assert str(e)=='deliberate_identity_error'
    else:raise AssertionError('Identity error swallowed')
assert calls['raise']==2
tests.append('metric_none_memoized_exceptions_not_cached_or_suppressed')

previous=json.loads((HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_TESTS.json').read_text())
assert previous['real_query_data_read'] is False
fixture=Path(previous['fixture']);payload=fixture/'payload';inputs=fixture/'input'
prior=json.loads((fixture/'output/r68_pubchem_catalogue_diagnostic.json').read_text())
prior['status']='INCOMPLETE_CPU_DIAGNOSIS';prior['completed_windows']=8;prior['windows']=prior['windows'][:8]
prior['raw_input_type_counts']={'str':48}
dest=HERE/'checks'/('catalogue_resume_fixture_'+str(os.getpid()));dest.mkdir()
prior_path=dest/'prior8.json';prior_path.write_text(json.dumps(prior,indent=2))
prior_sha=v2.sha(prior_path)
query=pq.read_table(payload/'queries.parquet',use_threads=False).to_pandas()
query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(float),query.adduct.values)
groups=list(query.groupby('molecule_id',sort=False));stores,_=v2.load_stores(inputs)
fields=list(prior['input_sha256'])
verified_prior,verified=v2.validate_resume(prior_path,payload,fields,groups,stores,expected_sha=prior_sha)
assert len(verified)==8 and all(r['candidate_identity_calls']==0 for r in verified)
for kind in ('wrong_hash','wrong_input','wrong_window'):
    bad=json.loads(json.dumps(prior))
    if kind=='wrong_input':bad['input_sha256']['queries.parquet']='0'*64
    if kind=='wrong_window':bad['windows'][0]['stores'][0]['window_mass_offsets_smiles_sha256']='0'*64
    p=dest/(kind+'.json');p.write_text(json.dumps(bad))
    try:v2.validate_resume(p,payload,fields,groups,stores,expected_sha='0'*64 if kind=='wrong_hash' else v2.sha(p))
    except AssertionError:pass
    else:raise AssertionError('Changed continuation accepted: '+kind)
tests.append('prior8_hash_inputs_order_and_catalogue_window_guards')
original_validate=v2.validate_resume
def fixture_validate(*args,**kwargs):return original_validate(*args,expected_sha=prior_sha,**kwargs)
v2.validate_resume=fixture_validate
out=dest/'output'
v2.main(SimpleNamespace(payload=str(payload),input_root=str(inputs),output_root=str(out),resume_report=str(prior_path),max_seconds=30))
result=json.loads((out/'r68_pubchem_catalogue_diagnostic_v2.json').read_text())
assert result['status']=='COMPLETE_CPU_DIAGNOSIS' and result['completed_windows']==20
assert result['resumed_completed_windows']==12 and result['totals']['rows']==72
assert result['cumulative_complete_window_totals']['rows']==120
assert result['completed_processing_order']==[14,8,9,10,11,12,13,15,16,17,18,19]
assert len(set(result['completed_processing_order']))==12
assert [w['query_index'] for w in result['windows']]==list(range(20))
assert result['totals']['mask_unkeyable_assertion']==24
assert result['unique_input_smiles_inspected']==6
tests.append('resume12_priority14_once_no_identity_processing_of_first8_combined20')
report=dict(status='PASS_SYNTHETIC_RESUME_AND_PARITY',tests=tests,real_data_read=False,
 source_sha256=v2.sha(HERE/'pubchem_catalogue_preflight_v2.py'),fixture=str(dest),
 production_prior_report_sha256=v2.PRIOR_REPORT_SHA,production_prior_pin_override_available_in_cli=False)
(HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_V2_TESTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

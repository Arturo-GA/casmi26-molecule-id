"""Synthetic18-window resume, empty-window, budget exit0 and error propagation."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
v3=load('test_v3',HERE/'pubchem_catalogue_preflight_v3.py')
chem=load('test_chem',ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py')
f1=Path(json.loads((HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_TESTS.json').read_text())['fixture'])
f2=Path(json.loads((HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_V2_TESTS.json').read_text())['fixture'])
dest=HERE/'checks'/('catalogue_resume18_fixture_'+str(os.getpid()));dest.mkdir()
payload=dest/'payload';payload.mkdir()
for source in (f1/'payload').iterdir():shutil.copyfile(source,payload/source.name)
query=pq.read_table(payload/'queries.parquet',use_threads=False).to_pandas()
query.loc[17,'precursor_mz']=chem.precursor_mz_from_mass(200.,'[M+H]+')
pq.write_table(pa.Table.from_pandas(query,preserve_index=False),payload/'queries.parquet')
manifest=json.loads((payload/'launch_manifest.json').read_text());manifest['files']['queries.parquet']=v3.sha(payload/'queries.parquet')
(payload/'launch_manifest.json').write_text(json.dumps(manifest))
query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(float),query.adduct.values)
groups=list(query.groupby('molecule_id',sort=False));stores,_=v3.load_stores(f1/'input')
prior=json.loads((f2/'output/r68_pubchem_catalogue_diagnostic_v2.json').read_text())
prior.update(status='INCOMPLETE_CPU_DIAGNOSIS',completed_windows=18,resumed_completed_windows=10)
prior['windows']=prior['windows'][:18]
prior['completed_processing_order']=[14,8,9,10,11,12,13,15,16,17]
target=float(groups[17][1].nm.median());_,signature,rows=v3.window_signature(stores,target);assert rows==0
prior['windows'][17].update(target_mass=target,counts={},stores=signature)
total=Counter()
for w in prior['windows']:
    if w['query_index'] in prior['completed_processing_order']:total.update(w['counts'])
prior['totals']=dict(total);prior['raw_input_type_counts']={'str':total['rows']+7}
prior['input_sha256']={n:v3.sha(payload/n) for n in prior['input_sha256']}
prior_path=dest/'prior18.json';prior_path.write_text(json.dumps(prior,indent=2))
pin=v3.sha(prior_path)
_,verified=v3.validate_resume(prior_path,payload,list(prior['input_sha256']),groups,stores,expected_sha=pin)
assert len(verified)==18 and verified[-1]['rows']==0 and all(w['candidate_identity_calls']==0 for w in verified)
tests=['prior18_input_window_hashes_and_empty17_verified_without_identity_processing']
base=f'''import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
p=Path({str(HERE/'pubchem_catalogue_preflight_v3.py')!r})
s=importlib.util.spec_from_file_location('v3_child',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
original=m.validate_resume
def validate(*args,**kwargs):return original(*args,expected_sha={pin!r},**kwargs)
m.validate_resume=validate
'''
for mode,budget in [('complete',30),('budget',0),('unexpected_error',30)]:
    out=dest/mode
    extra=''
    if mode=='unexpected_error':
        extra="def fail(*args,**kwargs):raise RuntimeError('intentional unexpected synthetic fault')\nm.inspect_candidate=fail\n"
    child=dest/(mode+'.py')
    child.write_text(base+extra+f"m.main(SimpleNamespace(payload={str(payload)!r},input_root={str(f1/'input')!r},output_root={str(out)!r},resume_report={str(prior_path)!r},max_seconds={budget}))\n")
    result=subprocess.run([sys.executable,'-I',str(child)],capture_output=True,text=True)
    report=json.loads((out/'r68_pubchem_catalogue_diagnostic_v3.json').read_text())
    assert report['prior_partial_rows_observed']==7
    if mode=='complete':
        assert result.returncode==0 and report['status']=='COMPLETE_CPU_DIAGNOSIS'
        assert report['completed_windows']==20 and report['resumed_completed_windows']==2
        assert report['completed_processing_order']==[18,19] and report['totals']['rows']==12
        assert report['cumulative_complete_window_totals']['rows']==114
        assert report['stop_reason']=='all_20_windows_complete'
    elif mode=='budget':
        assert result.returncode==0 and report['status']=='INCOMPLETE_CPU_DIAGNOSIS'
        assert report['completed_windows']==18 and report['resumed_completed_windows']==0
        assert report['controlled_budget_stop'] and report['stop_reason']=='budget_exhausted'
    else:
        assert result.returncode!=0 and report['status']=='INCOMPLETE_CPU_DIAGNOSIS'
        assert report['completed_windows']==18 and report['stop_reason']=='unexpected_exception'
        assert not report['controlled_budget_stop'] and 'intentional unexpected synthetic fault' in result.stderr
    tests.append(mode+'_subprocess_exit_and_report_correct')
summary=dict(status='PASS_SYNTHETIC_V3_CONTINUATION',tests=tests,real_query_data_read=False,
 source_sha256=v3.sha(HERE/'pubchem_catalogue_preflight_v3.py'),fixture=str(dest),
 production_prior_report_sha256=v3.PRIOR_REPORT_SHA,production_prior_pin_override_available_in_cli=False)
(HERE/'checks/PUBCHEM_CATALOGUE_PREFLIGHT_V3_TESTS.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

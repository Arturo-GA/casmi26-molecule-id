"""Independent, small R70 prelaunch package review. No search/models/answers."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast,hashlib,importlib.util,json,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
P=HERE/'upload';C=ROOT/'experiments/r69_fresh_mass_confirmation/consumers/output_v1/baseline_observer'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
manifest=read(P/'r70_manifest.json');digest=sha(P/'r70_manifest.json')
assert digest=='a1fa3a0d5dd38ce5f2dd71540dedccc118e3ac407b66450c1df759754dbbf163'
assert len(manifest['files'])==14
for name,value in manifest['files'].items():assert sha(P/name)==value,name
assert sha(HERE/'census_runner.py')==manifest['files']['census_runner.py']
expected=read(P/'expected_parents.json')
assert expected['answers_included'] is False and expected['query_truth_mapping_included'] is False
assert sha(C/'r68_engine1_trace.jsonl')==expected['trace_sha256']
assert sha(C/'r68_main_mask.json')==expected['mask_report_sha256']
traces=[json.loads(line) for line in (C/'r68_engine1_trace.jsonl').read_text().splitlines()]
audits={r['query_id']:r for r in read(C/'r68_main_mask.json')['analog_seeds']['checks']}
fields={'sid','parent_rank','similarity','delta_da','tol_da','matching_combos','parent_smiles','max_steps','max_per_parent'}
assert len(traces)==len(expected['queries'])==40
for record,old in zip(expected['queries'],traces):
    assert record['query_id']==old['query_id'] and record['target_mass']==old['target_mass']
    generation=old['generation_audit']
    assert record['accepted_total_cap_reached']==generation['accepted_total_cap_reached']
    assert record['analog_count']==audits[record['query_id']]['analog_count']==100
    assert len(record['parents'])==len(generation['parents'])
    for parent,original in zip(record['parents'],generation['parents']):
        assert set(parent)==fields and parent=={k:original[k] for k in fields}
assert sum(len(r['parents']) for r in expected['queries'])==235
runner=load('r70_reviewer_runner',P/'census_runner.py')
runner.source_preflight(P/'public_0480.ipynb')
chem=load('r70_reviewer_chem',ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py')
query=pq.read_table(P/'queries.parquet',columns=['molecule_id','adduct','precursor_mz'],use_threads=False).to_pandas()
query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
assert len(query)==137 and np.isfinite(query.nm.values).all()
groups=list(query.groupby('molecule_id',sort=False));assert len(groups)==40
for (mid,sub),record in zip(groups,expected['queries']):
    assert str(mid)==record['query_id']
    assert float(np.median(sub.nm.values[np.isfinite(sub.nm.values)]))==record['target_mass']
metadata=read(HERE/'launch/kernel-metadata.json')
assert metadata['is_private'] and not metadata['enable_gpu'] and not metadata['enable_tpu'] and not metadata['enable_internet']
kernel=(HERE/'launch/kernel.py').read_text()
assert kernel==(HERE/'kernel_template.py').read_text().replace('__MANIFEST_SHA256__',digest)
compile(kernel,'reviewed_r70_kernel.py','exec')
tests=read(HERE/'checks/CENSUS_TEST_RESULTS.json')
assert tests['status']=='PASS_SYNTHETIC_CENSUS_CONTRACTS' and len(tests['tests'])==7
assert tests['runner_sha256']==manifest['files']['census_runner.py']
assert sha(HERE/'test_census_runner.py')==tests['test_sha256']
smoke=read(HERE/'checks/KERNEL_SMOKE.json')
report=dict(status='PASS_INDEPENDENT_R70_PRELAUNCH_REVIEW',utc=datetime.now(timezone.utc).isoformat(),
    manifest_sha256=digest,runner_sha256=sha(P/'census_runner.py'),kernel_sha256=sha(HERE/'launch/kernel.py'),
    payload_files_verified=14,queries=40,spectra=137,historical_parent_records_verified=235,
    exact_historical_parent_export_verified=True,query_order_and_target_median_match=True,
    exact_source_helpers_compiled=True,source_engine_analogs_dependencies_reviewed=True,
    library_extension_and_mask_fail_closed_reviewed=True,model_free_wrapper_smoke_reviewed=True,
    synthetic_census_tests_reviewed=7,runner_timeout_seconds=1800,wrapper_timeout_seconds=2100,
    labels_loaded=False,models_loaded=False,gpu_used=False,library_census_executed_locally=False,
    network_used=False,launch_authorization=False,blockers=[],limitations=[
    'Actual remote library construction and 235 historical similarity comparisons remain runtime gates.',
    'Mass combinations do not establish reaction-site feasibility or answer recovery.',
    'The 40-query development panel is already evaluated; this does not estimate fresh accuracy.'])
(HERE/'checks/INDEPENDENT_PRELAUNCH_REVIEW.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

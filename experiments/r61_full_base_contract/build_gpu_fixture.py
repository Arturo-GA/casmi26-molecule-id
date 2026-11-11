"""Freeze checked smoke payload and notebook. Does not upload or execute GPU."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import ast,hashlib,json,shutil,importlib.util
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not(HERE/'GPU_BUILD.json').exists() and not(HERE/'push_intent.json').exists()
    assert read(HERE/'MASK_CHECKS.json')['status']=='PASS_MASK_CONTRACTS'
    assert read(HERE/'MASK_PREPARED.json')['groups_after_closure']==312
    for n,h in read(HERE/'INPUT_CONTRACT.json')['files'].items():assert sha(HERE/'inputs'/n)==h
    for n,h in read(HERE/'MASK_PREPARED.json')['files'].items():assert sha(HERE/'mask_inputs'/n)==h
    up=HERE/'upload';up.mkdir(exist_ok=False);launch=HERE/'launch';launch.mkdir(exist_ok=False)
    files={
        'queries.parquet':HERE/'inputs/queries_smoke12.parquet','sample.csv':HERE/'inputs/sample_smoke12.csv',
        'reference_identity_lookup.parquet':HERE/'mask_inputs/reference_identity_lookup.parquet',
        'reference_mask.json':HERE/'mask_inputs/reference_mask.json',
        'public_0480.ipynb':ROOT/'research/review_20261103/alexchilton_0480/casmi26-lb-0-480-neural-ensemble.ipynb',
        'metric_key.py':ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/metric_key.py',
        'mask_references.py':HERE/'mask_references.py','public_adapter.py':HERE/'public_adapter.py',
        'sitecustomize.py':HERE/'resource_hook.py','PROTOCOL.txt':HERE/'MASK_PROTOCOL.txt'}
    for name,source in files.items():shutil.copyfile(source,up/name)
    for p in up.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    spec=importlib.util.spec_from_file_location('r61_adapter_static',HERE/'public_adapter.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    patched=adapter.patched_runner((HERE/'source/runner.py').read_text(encoding='utf-8'));compile(patched,'nested_runner','exec')
    spec=importlib.util.spec_from_file_location('r61_mask_static',HERE/'mask_references.py');mask=importlib.util.module_from_spec(spec);spec.loader.exec_module(mask)
    frozen=read(HERE/'source/frozen_0465.ipynb');engine_code=''.join(frozen['cells'][32]['source'])
    compile(mask.patch_engine_cell(engine_code),'nested_engine_cell','exec')
    import pandas as pd
    q=pd.read_parquet(up/'queries.parquet');s=pd.read_csv(up/'sample.csv',dtype=str,keep_default_na=False)
    assert len(q)==51 and q.molecule_id.nunique()==12 and s.molecule_id.tolist()==read(HERE/'INPUT_CONTRACT.json')['smoke_ids']
    manifest=dict(experiment='R61-FULL-0480-MASKED-SMOKE12',utc=datetime.now(timezone.utc).isoformat(),
        files={p.name:sha(p) for p in up.iterdir()},query_columns=q.columns.tolist(),queries=12,spectra=51,
        labels_for_scoring_uploaded=False,aggregate_library_mask_only=True,development_queries_previously_observed=True,
        full_public_weights_exposed=True,private=True,competition_submission=False)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    dmeta=dict(id='jarturo/casmi26-r61-full-base-fixture-inputs',title='CASMI26 R61 Full Base Fixture Inputs',licenses=[dict(name='other')])
    (up/'dataset-metadata.json').write_text(json.dumps(dmeta,indent=2)+'\n',encoding='utf-8')
    meta=read(ROOT/'submissions/public_base_0480_ensemble/kernel-metadata.json')
    meta.update(id='jarturo/casmi26-r61-full-base-masked-smoke',title='CASMI26 R61 Full Base Masked Smoke')
    meta['dataset_sources']=[d for d in meta['dataset_sources'] if d!='jarturo/casmi26-r10-confirmation-private-inputs']+[dmeta['id']]
    assert meta['is_private'] and not meta['enable_internet'] and meta['enable_gpu']
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    kernel=(HERE/'kernel_template.py').read_text(encoding='utf-8').replace('__R61_MANIFEST_SHA__',sha(up/'launch_manifest.json'))
    compile(kernel,'kernel.py','exec');(launch/'kernel.py').write_text(kernel,encoding='utf-8')
    paths=list(files.values())+[HERE/'build_gpu_fixture.py',HERE/'kernel_template.py',HERE/'MASK_CHECKS.json',HERE/'MASK_PREPARED.json']
    report=dict(status='BUILT_NOT_LAUNCHED',utc=datetime.now(timezone.utc).isoformat(),
        input_manifest_sha256=sha(up/'launch_manifest.json'),kernel_sha256=sha(launch/'kernel.py'),
        metadata_sha256=sha(launch/'kernel-metadata.json'),payload_bytes=sum(p.stat().st_size for p in up.iterdir()),
        files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},
        nested_runner_and_engine_compile=True,queries=12,spectra=51,reference_groups=312,
        gpu_eta_minutes=[45,90],hard_timeout_seconds=7200,scoring_labels_uploaded=False,new_submission=False)
    (HERE/'GPU_BUILD.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
if __name__=='__main__':main()

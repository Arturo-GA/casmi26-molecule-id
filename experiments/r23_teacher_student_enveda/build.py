"""Generate derived sources and pin payload. Never execute or launch a job."""
import ast,hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];UP=HERE/'upload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def copy(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
def main():
    assert not (HERE/'push_intent.json').exists(),'Launched scientific payload is immutable'
    prep=read(HERE/'preparation_audit.json');assert prep['status']=='SELECTED_BLIND'
    for name,digest in prep['files'].items():assert sha(UP/name)==digest
    parent=ROOT/'experiments/r21_signal_confirmation_gpu_v2/upload'
    adapter=(parent/'public_adapter.py').read_text(encoding='utf-8')
    a="        code=''.join(c['source'])"
    b=a+"\n        if i==32:\n            from mask_references import patch_engine_cell\n            code=patch_engine_cell(code)"
    assert adapter.count(a)==1;adapter=adapter.replace(a,b)
    a="            scope['COMP']=os.environ['R10_COMP']"
    b=a+"\n        if i==36:\n            from mask_references import mask_main_caches\n            mask_main_caches(scope)\n        if i==37:\n            assert scope['_EXTERNAL_REFERENCE_STATE']['path'] is not None and not scope['_EXTERNAL_REFERENCE_STATE']['error'], 'Masked external reference library failed; no fallback benchmark'"
    assert adapter.count(a)==1;adapter=adapter.replace(a,b)
    a="    integrity['faults']=faults"
    b="    reference_audits={name:json.loads((root/('r23_reference_'+name+'.json')).read_text()) for name in ('main','engine2')}\n    assert all(a['status']=='PASS' and a['identities_removed']==100 and a['remaining_forbidden']==0 for a in reference_audits.values())\n    integrity['reference_exclusion']=reference_audits\n    integrity['pretraining_exposure']='public final neural explicitly refit on these identities; paired incremental teacher test only'\n"+a
    assert adapter.count(a)==1;adapter=adapter.replace(a,b)
    adapter=adapter.replace("'export label-free candidate context']", "'export label-free candidate context','R23 remove query-identity references from both engines and external extension; preserve catalogues']")
    ast.parse(adapter);(UP/'public_adapter.py').write_text(adapter,encoding='utf-8')
    for name in ('public_0479.ipynb','rdkit_bootstrap.py','metric_key.py'):copy(parent/name,UP/name)
    for name in ('mask_references.py','preflight.py','check_contracts.py','PROTOCOL.txt'):copy(HERE/name,UP/name)
    copy(ROOT/'experiments/r21_signal_confirmation_gpu_v2/make_features.py',UP/'make_features.py')
    # Flat transport: no archive-expansion assumptions. Engine package is installed by kernel.
    engine=ROOT/'experiments/r21_signal_confirmation_gpu_v2/staging/engine'
    for name in ('common.py','graph_fragments.py','gpu_features.py','prepare.py'):copy(engine/name,UP/('engine_'+name))
    for p in UP.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    # Compile both nested adapter layers without executing the public pipeline.
    import importlib.util
    spec=importlib.util.spec_from_file_location('r23_adapter_check',UP/'public_adapter.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original=(ROOT/'research/review_20261101/alexchilton/extracted/cell_10_2_MODULES__runner_py__.txt').read_text(encoding='utf-8')
    patched=module.patched_runner(original);ast.parse(patched)
    manifest=dict(experiment='R23-TEACHER-EN VEDA'.replace(' ',''),files={p.name:sha(p) for p in UP.iterdir() if p.is_file() and p.name not in ('launch_manifest.json','dataset-metadata.json')},queries=100,spectra=prep['spectra'],source_sha256=sha(UP/'public_0479.ipynb'),answer_file_not_uploaded=True,labels_for_scoring_not_uploaded=True,reference_mask_only_custodian=True,known_public_pretraining_exposure=100,private=True,competition_submission=False)
    (UP/'launch_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r23-teacher-blind-enveda-inputs',title='CASMI26 R23 Teacher Blind Enveda Inputs',licenses=[dict(name='other')]),indent=2),encoding='utf-8')
    meta=read(ROOT/'experiments/r21_signal_confirmation_gpu_v2/kernel-metadata.json');meta.update(id='jarturo/casmi26-r23-blind-teacher-enveda-gpu',title='CASMI26 R23 Blind Teacher Enveda GPU')
    meta['dataset_sources']=[p for p in meta['dataset_sources'] if p!='jarturo/casmi26-r21-r22-private-inputs']+['jarturo/casmi26-r23-teacher-blind-enveda-inputs']
    meta['kernel_sources']=[]
    (HERE/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    body=(HERE/'kernel_template.py').read_text(encoding='utf-8').replace('__PINNED_MANIFEST_SHA__',sha(UP/'launch_manifest.json'));ast.parse(body);(HERE/'kernel.py').write_text(body,encoding='utf-8')
    report=dict(status='BUILT_NOT_LAUNCHED',input_manifest_sha256=sha(UP/'launch_manifest.json'),kernel_sha256=sha(HERE/'kernel.py'),input_files=len(manifest['files']),payload_bytes=sum(p.stat().st_size for p in UP.iterdir() if p.is_file()),protocol_sha256=prep['protocol_sha256'],masked_reference_adapter_compiles=True)
    (HERE/'build_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

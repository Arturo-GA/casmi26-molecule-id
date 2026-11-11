"""Input dataset v3; next kernel version2 reuses verified costly upstream exports."""
from pathlib import Path
import json,hashlib,shutil
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not(HERE/'GPU_REPLAY_BUILD.json').exists()
    audit=read(HERE/'UPSTREAM_REUSE_AUDIT.json');assert audit['status']=='PASS_UPSTREAM_REUSE_ONLY'
    prior=read(HERE/'upload_v2/launch_manifest.json')
    up=HERE/'upload_replay_v3';up.mkdir(exist_ok=False)
    launch=HERE/'launch_replay_v2';launch.mkdir(exist_ok=False)
    for name,h in prior['files'].items():
        assert sha(HERE/'upload_v2'/name)==h,name
        shutil.copyfile(HERE/'upload_v2'/name,up/name)
    for name,item in audit['files'].items():
        assert sha(HERE/item['source'])==item['sha256'],name
        shutil.copyfile(HERE/item['source'],up/name)
    for name in ('UPSTREAM_REUSE_AUDIT.json','replay_hooks.py'):
        shutil.copyfile(HERE/name,up/name)
    adapter=(up/'public_adapter.py').read_text(encoding='utf-8')
    needle="        print('R61 OUTER CELL',i,'DONE',flush=True)"
    replacement="""        if i==12:
            from replay_hooks import install
            install(scope,payload,root)
            adaptations.append(dict(cell=i,change='reuse verified frozen exports; both scorers and final layers rerun'))
        print('R61 OUTER CELL',i,'DONE',flush=True)"""
    assert adapter.count(needle)==1;adapter=adapter.replace(needle,replacement)
    needle="    assert sha(root/'ours_bundle/final_model.pt')==SECOND_SHA"
    replacement=needle+"\n    from replay_hooks import check_replay\n    check_replay(scope,payload,root)"
    assert adapter.count(needle)==1;adapter=adapter.replace(needle,replacement)
    compile(adapter,'public_adapter_replay.py','exec')
    (up/'public_adapter.py').write_text(adapter,encoding='utf-8')
    manifest=dict(prior);manifest.update(utc=datetime.now(timezone.utc).isoformat(),artifact_version=3,
        replay_upstream_version=1,upstream_audit_sha256=sha(up/'UPSTREAM_REUSE_AUDIT.json'),
        files={p.name:sha(p) for p in up.iterdir()},no_retrieval_or_engine_recomputation=True)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    shutil.copyfile(HERE/'upload/dataset-metadata.json',up/'dataset-metadata.json')
    template=(HERE/'launch_v2/kernel.py').read_text(encoding='utf-8')
    oldpin=read(HERE/'GPU_BUILD_V2.json')['manifest_sha256']
    assert template.count(oldpin)==1
    kernel=template.replace(oldpin,sha(up/'launch_manifest.json')).replace('elapsed>=6600','elapsed>=900')
    kernel=kernel.replace('hard budget6600s','hard budget900s')
    needle="'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json']"
    assert kernel.count(needle)==1
    kernel=kernel.replace(needle,"'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json','r61_replay_check.json']")
    compile(kernel,'kernel_replay.py','exec');(launch/'kernel.py').write_text(kernel,encoding='utf-8')
    for p in up.glob('*.py'):compile(p.read_text(encoding='utf-8'),p.name,'exec')
    metadata=read(HERE/'launch_v2/kernel-metadata.json');assert not metadata['kernel_sources']
    (launch/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    report=dict(utc=datetime.now(timezone.utc).isoformat(),status='REPLAY_BUILT_NOT_LAUNCHED',
        dataset_version=3,next_kernel_version=2,manifest_sha256=sha(up/'launch_manifest.json'),
        kernel_sha256=sha(launch/'kernel.py'),metadata_sha256=sha(launch/'kernel-metadata.json'),
        payload_bytes=sum(p.stat().st_size for p in up.iterdir()),upstream_audit_sha256=sha(up/'UPSTREAM_REUSE_AUDIT.json'),
        source_and_weights_unchanged=True,all_downstream_layers_recomputed=True,
        neural_public_replay_and_outsider_replay_required=True,eta_minutes=[10,20],hard_timeout_seconds=1200,
        new_submission=False,trained=False)
    (HERE/'GPU_REPLAY_BUILD.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

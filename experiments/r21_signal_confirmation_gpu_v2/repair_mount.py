"""Build and validate a transport-only correction against Kaggle's actual downloaded dataset."""
import ast,hashlib,json,shutil,zipfile
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    up=HERE/'upload';remote=HERE/'remote_input_v1';out=HERE/'checks/mount_repair';out.mkdir(parents=True,exist_ok=False)
    outer=list(remote.glob('*.zip'));assert len(outer)==1;mounted=out/'mounted'
    with zipfile.ZipFile(outer[0]) as z:
        for name in z.namelist():assert not Path(name).is_absolute() and '..' not in Path(name).parts
        z.extractall(mounted)
    assert not (mounted/'runtime_assets.zip').exists() and (mounted/'runtime_assets').is_dir()
    assert sha(mounted/'launch_manifest.json')==sha(up/'launch_manifest.json')
    with zipfile.ZipFile(up/'runtime_assets.zip') as z:members={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
    pins=dict(PINNED_INPUT_MANIFEST_SHA=sha(up/'launch_manifest.json'),PINNED_ARCHIVE_SHA=sha(up/'runtime_assets.zip'),ASSET_HASHES=members)
    helper=(HERE/'payload_loader.py').read_text();source=(HERE/'snapshots/v1/kernel.py').read_text()
    constants='\n# Dataset transport correction: original scientific payload remains byte-identical.\n'+'\n'.join(k+'='+repr(v) for k,v in pins.items())+'\n'+helper+'\n'
    source=source.replace('\ndef read(p):',constants+'\ndef read(p):',1)
    begin=source.index('    manifest=read(marker);source=marker.parent;payload=ROOT/');end=source.index("    os.environ['PYTHONPATH']",begin)
    source=source[:begin]+"    manifest=read(marker);source=marker.parent;payload=ROOT/'payload'\n    mount=install_payload(source,payload,manifest);save(ROOT/'payload_mount_audit.json',mount);print('PAYLOAD VERIFIED',json.dumps(mount),flush=True)\n"+source[end:]
    ast.parse(source)
    ns=dict(hashlib=hashlib,shutil=shutil,zipfile=zipfile,Path=Path,**pins);exec(compile(helper,'payload_loader.py','exec'),ns)
    manifest=json.loads((up/'launch_manifest.json').read_text());load=ns['install_payload'];expanded=load(mounted,out/'expanded_payload',manifest);archived=load(up,out/'archived_payload',manifest)
    assert expanded['mode']=='kaggle_expanded_archive' and archived['mode']=='intact_archive'
    for name in members:assert sha(out/'expanded_payload'/name)==sha(out/'archived_payload'/name)==members[name]
    candidate=mounted/'runtime_assets/engine/prepare.py';original=candidate.read_bytes();candidate.write_bytes(original+b'\n# corrupt fixture')
    try:load(mounted,out/'corrupt_payload',manifest)
    except AssertionError:rejected=True
    else:rejected=False
    candidate.write_bytes(original);assert rejected
    missing=mounted/'runtime_assets/engine/prepare.py';saved=missing.with_suffix('.saved');missing.rename(saved)
    try:load(mounted,out/'missing_payload',manifest)
    except AssertionError:rejected_missing=True
    else:rejected_missing=False
    saved.rename(missing);assert rejected_missing
    (HERE/'kernel.py').write_text(source,encoding='utf-8')
    report=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),failure_reproduced='original ZIP absent after Kaggle automatic extraction',downloaded_remote_dataset_checked=True,remote_dataset_archive_sha256=sha(outer[0]),expanded=expanded,archived=archived,corrupt_member_rejected=rejected,missing_member_rejected=rejected_missing,scientific_inputs_unchanged=True,old_kernel_sha256=sha(HERE/'snapshots/v1/kernel.py'),new_kernel_sha256=sha(HERE/'kernel.py'),source_manifest_sha256=pins['PINNED_INPUT_MANIFEST_SHA'],gpu_used=False)
    (HERE/'mount_repair_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

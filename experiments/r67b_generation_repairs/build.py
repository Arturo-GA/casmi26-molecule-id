"""Freeze an allowlisted private R67B package. No network or answer access."""
import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATASET='jarturo/casmi26-r67b-generation-repairs-inputs'
KERNEL='jarturo/casmi26-r67b-generation-repairs'
SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA='d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    assert not (HERE/'BUILD.json').exists() and not (HERE/'upload').exists()
    assert shutil.disk_usage(ROOT).free>20*2**30
    panel=HERE/'panel';safe=json.loads((panel/'safe_manifest.json').read_text())
    assert safe['n_queries']==20 and safe['n_spectra']==75 and not safe['selection_uses_previous_predictions']
    prev=ROOT/'experiments/r61_full_base_bridge96/upload'
    assert sha(prev/'public_0480.ipynb')==SOURCE_SHA
    frozen=ROOT/'research/r67_class3_generation_audit/source0480/frozen.ipynb'
    assert sha(frozen)==FROZEN_SHA
    assert sha(panel/'queries.parquet')==safe['query_sha256']
    assert sha(panel/'sample.csv')==safe['sample_sha256']
    spec=safe['mask_payload']
    mask=panel/spec['reference_mask_relative_path'];lookup=panel/spec['lookup_relative_path']
    assert sha(mask)==spec['reference_mask_sha256'] and sha(lookup)==spec['lookup_sha256']
    files={
      'public_0480.ipynb':prev/'public_0480.ipynb','frozen.ipynb':frozen,
      'metric_key.py':prev/'metric_key.py','sitecustomize.py':prev/'sitecustomize.py',
      'legacy_mask.py':ROOT/'experiments/r61_full_base_contract/mask_references.py',
      'component_runner.py':HERE/'component_runner.py','component_mask.py':HERE/'component_mask.py',
      'generation_patch.py':HERE/'generation_patch.py','queries.parquet':panel/'queries.parquet',
      'sample.csv':panel/'sample.csv','safe_manifest.json':panel/'safe_manifest.json',
      'panel_protocol.txt':panel/'PROTOCOL.txt','PROTOCOL.txt':HERE/'PROTOCOL.txt',
      'reference_mask.json':mask,'reference_identity_lookup.parquet':lookup}
    historical=json.loads((prev.parent/'output/v43_mounted_input_hashes.json').read_text())
    required=('casmi26-fpnet-full1/fpnet_full1.pt','pool_lsid.npy','pool_lpmid.npy','casmi26-v4b-models/MANIFEST.json',
              'enveda-CASMI26-molecule-id-mass-spectra/train.parquet')
    selected=[]
    for suffix in required:
        found=[x for x in historical if x['path'].endswith('/'+suffix)]
        assert len(found)==1,suffix
        selected.append(dict(found[0],relative_suffix=suffix))
    pinpath=HERE/'historical_asset_pins.json'
    pinpath.write_text(json.dumps(dict(source='R61 actual full0480 run',assets=selected,
      full1_pin_scope='historical byte count plus first/last4MiB; record full runtime SHA separately'),indent=2)+'\n')
    files['historical_asset_pins.json']=pinpath
    for name,p in files.items():
        assert p.is_file(),name
        if p.suffix=='.py':compile(p.read_text(encoding='utf-8'),str(p),'exec')
    up=HERE/'upload';up.mkdir();launch=HERE/'launch';launch.mkdir()
    for name,p in files.items():shutil.copyfile(p,up/name)
    manifest=dict(utc=datetime.now(timezone.utc).isoformat(),experiment='R67B_GENERATION_REPAIRS',
      scope='ENGINE1_COMPONENT_NOT_FULL0480',source_sha256=SOURCE_SHA,frozen_sha256=FROZEN_SHA,
      files={n:sha(up/n) for n in files},n_queries=20,n_spectra=75,arms=['baseline_observer','mass_delta_only','reverse_order_only'],
      labels_uploaded=False,query_truth_mapping_uploaded=False,private=True,competition_submission=False,
      hard_timeout_seconds=5400,weights_heldout=False,source_train_exposure=True)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    dmeta=json.loads((prev/'dataset-metadata.json').read_text())
    dmeta.update(id=DATASET,title='CASMI26 R67B Generation Repairs Inputs')
    (up/'dataset-metadata.json').write_text(json.dumps(dmeta,indent=2)+'\n')
    kernel=(HERE/'kernel_template.py').read_text().replace('__MANIFEST_SHA256__',sha(up/'launch_manifest.json'))
    assert '__MANIFEST_SHA256__' not in kernel;compile(kernel,'kernel.py','exec')
    (launch/'kernel.py').write_text(kernel,encoding='utf-8')
    meta=json.loads((prev.parent/'launch/kernel-metadata.json').read_text())
    meta.update(id=KERNEL,title='CASMI26 R67B Generation Repairs')
    meta['dataset_sources']=[d for d in meta['dataset_sources'] if d.startswith('dmitriigluzdov/') or d=='metric/rdkit-2026-3-3-wheel']+[DATASET]
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    build=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',dataset=DATASET,kernel=KERNEL,
      manifest_sha256=sha(up/'launch_manifest.json'),kernel_sha256=sha(launch/'kernel.py'),metadata_sha256=sha(launch/'kernel-metadata.json'),
      builder_sha256=sha(Path(__file__)),payload_bytes=sum(p.stat().st_size for p in up.iterdir()),
      labels_read=False,answers_uploaded=False,training=False,submission=False)
    (HERE/'BUILD.json').write_text(json.dumps(build,indent=2)+'\n');print(json.dumps(build,indent=2))
if __name__=='__main__':main()

"""Replace rejected notebook dependency with exact locally cached public artifact."""
from pathlib import Path
import hashlib,json,shutil
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    assert not(HERE/'GPU_BUILD_V2.json').exists()
    prior=read(HERE/'GPU_BUILD.json')
    assert sha(HERE/'launch/kernel.py')==prior['kernel_sha256']
    for rel,h in prior['files'].items():assert sha(ROOT/rel)==h,rel
    weights=ROOT/'experiments/r48_public_base_transfer/cache/public0480/ours_bundle/final_model.pt'
    config=weights.with_name('config_used.json')
    assert sha(weights)=='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
    up=HERE/'upload_v2';up.mkdir(exist_ok=False);launch=HERE/'launch_v2';launch.mkdir(exist_ok=False)
    previous=read(HERE/'upload/launch_manifest.json')
    for name,h in previous['files'].items():
        assert sha(HERE/'upload'/name)==h,name
        shutil.copyfile(HERE/'upload'/name,up/name)
    shutil.copyfile(weights,up/'final_model.pt');shutil.copyfile(config,up/'config_used.json')
    adapter=(HERE/'public_adapter.py').read_text(encoding='utf-8')
    needle="    source=payload/'public_0480.ipynb';assert sha(source)==SOURCE_SHA"
    added="""    model_hits=[p for p in Path('/kaggle/input').rglob('final_model.pt') if (p.parent/'config_used.json').exists() and sha(p)==SECOND_SHA]
    assert len(model_hits)==1,'Missing pinned second model; stop before full pipeline'
"""
    assert adapter.count(needle)==1;adapter=adapter.replace(needle,added+needle)
    compile(adapter,'public_adapter_v2.py','exec');(up/'public_adapter.py').write_text(adapter,encoding='utf-8')
    manifest=dict(previous);manifest.update(utc=datetime.now(timezone.utc).isoformat(),artifact_version=2,
        files={p.name:sha(p) for p in up.iterdir()},
        attachment_repair='Exact cached second public scorer; kernel-output source unavailable',
        second_model_sha256=sha(weights),second_config_used_sha256=sha(config),weights_changed=False)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    shutil.copyfile(HERE/'upload/dataset-metadata.json',up/'dataset-metadata.json')
    kernel=(HERE/'kernel_template.py').read_text(encoding='utf-8')
    needle="    import pandas as pd,torch"
    guard="""    model_candidates=[p for p in Path('/kaggle/input').rglob('final_model.pt') if (p.parent/'config_used.json').exists() and sha(p)==manifest['second_model_sha256']]
    assert len(model_candidates)==1,'Missing pinned second scorer: no expensive work permitted'
"""
    assert kernel.count(needle)==1;kernel=kernel.replace(needle,guard+needle).replace('__R61_MANIFEST_SHA__',sha(up/'launch_manifest.json'))
    compile(kernel,'kernel_v2.py','exec');(launch/'kernel.py').write_text(kernel,encoding='utf-8')
    meta=read(HERE/'launch/kernel-metadata.json');meta['kernel_sources']=[]
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    report=dict(utc=datetime.now(timezone.utc).isoformat(),status='V2_BUILT_AWAIT_V1_TERMINAL',
        change='only asset transport and early missing-model guard',source_notebook_changed=False,models_changed=False,
        query_and_mask_hashes_unchanged=all(manifest['files'][name]==previous['files'][name] for name in ['queries.parquet','sample.csv','reference_identity_lookup.parquet','reference_mask.json']),
        original_source=prior['kernel_sha256'],manifest_sha256=sha(up/'launch_manifest.json'),kernel_sha256=sha(launch/'kernel.py'),
        metadata_sha256=sha(launch/'kernel-metadata.json'),checkpoint_sha256=sha(weights),checkpoint_bytes=weights.stat().st_size,
        checkpoint_provenance='previous0.480output; R48 pin c08d2101; official train only',payload_bytes=sum(p.stat().st_size for p in up.iterdir()),
        before_gpu_requires='V1 terminal state, dataset ready and exact model preflight',competition_submission=False)
    (HERE/'GPU_BUILD_V2.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

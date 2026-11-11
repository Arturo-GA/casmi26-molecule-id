"""Read-only frozen release binding; hash masks without parsing their contents."""
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
R69=HERE.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(R69/'upload'))
import producer_preflight


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    upload,launch,panel=R69/'upload',R69/'launch',R69/'panel'
    build=read(R69/'BUILD.json');manifest=read(upload/'launch_manifest.json')
    assert sha(upload/'launch_manifest.json')==build['manifest_sha256']=='05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
    assert sha(launch/'kernel.py')==build['kernel_sha256']=='de07c0a1d66473417568086a9c0711c19d92e2162fbaffa4095493cb78944706'
    assert sha(launch/'kernel-metadata.json')==build['metadata_sha256']
    assert sha(R69/'build_producer.py')==build['builder_sha256']
    allowed={'engine2_producer.py','producer_preflight.py','component_mask.py','engine2_mask.py',
        'metric_key.py','sitecustomize.py','legacy_mask.py','PROTOCOL.txt','public_0480.ipynb',
        'queries.parquet','sample.csv','safe_manifest.json','panel_protocol.txt',
        'reference_mask.json','reference_identity_lookup.parquet'}
    assert set(manifest['files'])==allowed
    extra={p.name for p in upload.iterdir()}-(allowed|{'launch_manifest.json','dataset-metadata.json'})
    for name,digest in manifest['files'].items():
        assert sha(upload/name)==digest,('Package byte mismatch',name)
        if name.endswith('.py'):
            assert sha(R69/name)==digest,('Reviewed working source differs',name)
            compile((upload/name).read_text(encoding='utf-8'),name,'exec')
    safe=read(upload/'safe_manifest.json');preparation=read(panel/'PREPARATION_AUDIT.json')
    assert sha(panel/'safe_manifest.json')==manifest['panel_manifest_sha256']==manifest['files']['safe_manifest.json']==preparation['safe_manifest_sha256']
    assert preparation['status']=='PASS_PREPARATION_AUDIT'
    assert sha(panel/'PREPARATION_AUDIT.json')==build['panel_preparation_audit_sha256']=='f66492479fbd720c12eb72dc32fe859fa649d60124f943895bc4171ca17e566c'
    assert sha(panel/'PANEL_FREEZE.json')=='589b1f3af7c16cf6b1b2fc3de1b7ea63c70e49573c8254af3f8c3fe63418fd30'
    assert manifest['n_queries']==safe['n_queries']==40 and manifest['n_spectra']==safe['n_spectra']==137
    assert safe['withdrawn_count']==24 and safe['control_count']==16
    assert safe['query_sha256']==manifest['files']['queries.parquet']
    assert safe['sample_sha256']==manifest['files']['sample.csv']
    assert safe['mask_payload']['reference_mask_sha256']==manifest['files']['reference_mask.json']
    assert safe['mask_payload']['lookup_sha256']==manifest['files']['reference_identity_lookup.parquet']
    assert set(manifest['engine2_historical_partial_pins'])=={'train','ranker/rank_train.npz','ranker/sim_rank_rows_nofp.npz'}
    assert manifest['historical_full_engine2_asset_roster_verified'] is False
    assert manifest['labels_uploaded'] is False and manifest['query_truth_mapping_uploaded'] is False
    assert manifest['hard_timeout_seconds']==12600
    meta=read(launch/'kernel-metadata.json')
    assert meta['id']==build['kernel'] and meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    assert build['dataset'] in meta['dataset_sources']
    assert not meta['kernel_sources'] and not meta['model_sources']
    code=(launch/'kernel.py').read_text(encoding='utf-8')
    compile(code,'frozen_kernel.py','exec')
    tree=ast.parse(code)
    guard=next(n for n in ast.walk(tree) if isinstance(n,ast.Assert) and
               isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='fp_names')
    assert ast.literal_eval(guard.test.comparators[0])==['fp_merged_m1.pt','fp_single_s2.pt']
    spawn=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and isinstance(n.func.value,ast.Name) and n.func.value.id=='subprocess' and n.func.attr=='Popen')
    assert guard.lineno<spawn.lineno
    receipt=producer_preflight.check(upload)
    assert receipt==read(R69/'producer_source_preflight_build.json')
    assert not extra,('Unmanifested payload entries',sorted(extra))
    result=dict(status='PASS_INDEPENDENT_FROZEN_PACKAGE_REVIEW',manifest_sha256=build['manifest_sha256'],
        kernel_sha256=build['kernel_sha256'],producer_sha256=manifest['files']['engine2_producer.py'],
        preflight_sha256=manifest['files']['producer_preflight.py'],n_queries=40,n_spectra=137,
        masked_groups=24,controls=16,whitelisted_payload_files=len(allowed),
        preparation_bound_to_safe_manifest=True,panel_freeze_verified=True,
        exact_two_fp_roster_guard_before_child=True,source_preflight_matches_build=True,
        mask_contents_parsed=False,answers_read=False,queries_semantically_evaluated=False,
        model_or_gpu_execution=False,network_used=False,
        limitations=['Runtime assets, environment and numerical inference remain unexecuted',
          'Only three public Engine2 input assets have historical full checksums; others bind fresh',
          'Mandatory runtime40-record and24-group masks must still pass'])
    (HERE/'reviewer_frozen_package.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()

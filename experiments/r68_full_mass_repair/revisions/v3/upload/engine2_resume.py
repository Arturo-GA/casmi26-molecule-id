"""Explicitly reuse the byte-identical Engine2 outputs sealed from R68v2.

No inference, ranker fitting, candidate reconstruction or outcome selection.
The original computation and this loader have different, recorded source hashes.
"""
from __future__ import annotations
import ast,base64,hashlib,json,os,shutil
from pathlib import Path
from typing import Any

FREEZE_SHA256='22c04c3a2ef82a5f38f7ecfa91e0a0e21f3a5598b20af1668e432361504d83cf'
ORIGINAL_CELL32_SHA256='90af83b179e38273c2a3e7f6bd6719f3dabc062404f87c06b09664926f5a519e'
COMPUTATION_CELL32_SHA256='c23c5db7871786d6d4adca03ee2209f34ad8c22f2e2791f13c6a1e745ae17651'
SOURCE_SHA256='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
ORIGIN_ARM='baseline_observer'  # Fixed before replay; both origins are byte-identical.
# Flat payload filenames: compatible with existing kernel basename whitelist.
CACHE_FILES={
    'eng_lists.json':'engine2_cached_lists.json',
    'r68_engine2_mask.json':'engine2_cached_mask.json',
    'r68_source_preflight.json':'engine2_cached_preflight.json',
    'r68_executed_frozen_cells.json':'engine2_cached_cells.json',
    'eng/casmi_engine.py':'engine2_cached_casmi_engine.py',
    'eng/pv.py':'engine2_cached_pv.py',
    'eng/pv_fp.py':'engine2_cached_pv_fp.py',
    'eng/eng_runner.py':'engine2_cached_runner.py',
}

def sha(path: str|Path) -> str:
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def text_sha(text: str) -> str:return hashlib.sha256(text.encode()).hexdigest()
def read(path: str|Path) -> Any:return json.loads(Path(path).read_text(encoding='utf-8'))

def original_cell(payload: str|Path) -> str:
    notebook=read(Path(payload)/'public_0480.ipynb')
    node=next(n for n in ast.parse(''.join(notebook['cells'][11]['source'])).body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
    frozen=json.loads(base64.b64decode(ast.literal_eval(node.value),validate=True))
    return ''.join(frozen['cells'][32]['source'])

def make_resume_cell32(original: str) -> str:
    """Validate original computation source, return an explicitly different loader."""
    from engine2_mask import patch_engine_cell
    assert text_sha(original)==ORIGINAL_CELL32_SHA256,'Unpinned original Engine2 cell'
    computation=patch_engine_cell(original)
    assert text_sha(computation)==COMPUTATION_CELL32_SHA256,'Engine2 computation contract changed'
    loader=("# R68: Engine2 is REUSED from sealed v2; no Engine2 computation executes here.\n"
            "import os as _r68_resume_os\n"
            "from engine2_resume import resume_engine2 as _r68_resume_engine2\n"
            "_R68_ENGINE2_REUSE = _r68_resume_engine2(globals(), payload=_r68_resume_os.environ['R68_PAYLOAD'], root='/kaggle/working')\n")
    compile(loader,'r68_engine2_cache_loader','exec')
    assert text_sha(loader)!=COMPUTATION_CELL32_SHA256
    return loader

def validate_cache(payload: str|Path) -> dict[str,Any]:
    """CPU-only provenance and byte/schema preflight, no numerical data loaded."""
    payload=Path(payload)
    assert sha(payload/'engine2_cache_freeze.json')==FREEZE_SHA256,'Unpinned Engine2 freeze'
    freeze=read(payload/'engine2_cache_freeze.json')
    assert freeze['status']=='PASS_SHARED_ENGINE2_CACHE_FREEZE'
    assert all(freeze['comparison'].values()) and not freeze['selection_by_outcome']
    assert freeze['source_sha256']==SOURCE_SHA256
    for filename,key in (('public_0480.ipynb','source_sha256'),('queries.parquet','query_sha256'),
                         ('sample.csv','sample_sha256'),('reference_mask.json','mask_sha256'),
                         ('reference_identity_lookup.parquet','lookup_sha256')):
        assert sha(payload/filename)==freeze[key],'Engine2 cache input mismatch: '+filename
    origin=freeze['arms'][ORIGIN_ARM]
    assert origin['version']==2 and origin['engine1_not_started'] is True
    assert origin['source_cell32_sha256']==COMPUTATION_CELL32_SHA256
    for original,flat in CACHE_FILES.items():
        assert sha(payload/flat)==origin['files'][original],'Engine2 cached artifact mismatch: '+flat
    assert sha(payload/CACHE_FILES['eng_lists.json'])==freeze['shared_cache_sha256']
    assert all(arm['files']['eng_lists.json']==freeze['shared_cache_sha256'] for arm in freeze['arms'].values())
    lists=read(payload/CACHE_FILES['eng_lists.json'])
    canon=json.dumps(lists,sort_keys=True,separators=(',',':'),allow_nan=False)
    assert text_sha(canon)==freeze['canonical_cache_sha256'],'Engine2 canonical cache mismatch'
    assert len(lists)==20
    for value in lists.values():
        assert set(value)=={'smiles','keys'}
        assert 1<=len(value['smiles'])==len(value['keys'])<=40
        assert len(value['keys'])==len(set(value['keys']))
    cached_mask=read(payload/CACHE_FILES['r68_engine2_mask.json'])
    assert cached_mask['status']=='PASS_ENGINE2_RETRIEVAL_MASK'
    assert cached_mask['mask_sha256']==freeze['mask_sha256'] and cached_mask['lookup_sha256']==freeze['lookup_sha256']
    cached_preflight=read(payload/CACHE_FILES['r68_source_preflight.json'])
    cached_cells=read(payload/CACHE_FILES['r68_executed_frozen_cells.json'])
    computation=next(r for r in cached_preflight['cells'] if r['cell']==32)
    assert computation['original_sha256']==ORIGINAL_CELL32_SHA256
    assert computation['executed_sha256']==COMPUTATION_CELL32_SHA256
    assert [r for r in cached_cells if r['cell']==32]==[computation]
    loader=make_resume_cell32(original_cell(payload))
    return dict(freeze=freeze,origin=origin,lists=lists,mask=cached_mask,
                loader_sha256=text_sha(loader),original_cell_sha256=ORIGINAL_CELL32_SHA256,
                computation_cell_sha256=COMPUTATION_CELL32_SHA256)

def resume_engine2(scope: dict[str,Any], *, payload: str|Path, root: str|Path) -> dict[str,Any]:
    """Set only predictive global ENG; copy original evidence with explicit reuse."""
    import pandas as pd
    import pyarrow.parquet as pq
    from component_mask import RetrievalMask
    from engine2_mask import audit_engine2_coverage
    payload,root=Path(payload),Path(root)
    verified=validate_cache(payload);freeze=verified['freeze'];lists=verified['lists']
    arm=os.environ['R68_ARM'];assert arm in ('baseline_observer','mass_delta_only')
    assert 'ENG' not in scope,'Refuse to replace an existing Engine2 result'
    actual=[r for r in scope.get('_R68_EXECUTED_CELLS',[]) if r['cell']==32]
    assert len(actual)==1,'Missing/duplicate actual loader source receipt'
    assert actual[0]==dict(cell=32,original_sha256=ORIGINAL_CELL32_SHA256,
                           executed_sha256=verified['loader_sha256']),'Loader source receipt differs'
    comp=Path(scope['COMP'])
    assert sha(comp/'test.parquet')==freeze['query_sha256']
    assert sha(comp/'sample_submission.csv')==freeze['sample_sha256']
    query=pq.read_table(comp/'test.parquet',columns=['molecule_id'],use_threads=False).to_pandas()
    sample=pd.read_csv(comp/'sample_submission.csv',usecols=['molecule_id'],dtype=str)
    assert len(query)==75 and len(sample)==20 and sample.molecule_id.is_unique
    assert set(query.molecule_id.astype(str))==set(sample.molecule_id)==set(lists)
    coverage=audit_engine2_coverage(dict(te=query,ENG=lists),payload/CACHE_FILES['r68_engine2_mask.json'])
    mask=RetrievalMask(payload)
    assert not any(mask.forbidden(s,k) for item in lists.values() for s,k in zip(item['smiles'],item['keys']))
    for name in ('eng_lists.json','r68_engine2_mask.json','r68_engine2_reuse.json'):
        assert not (root/name).exists(),'Refusing stale Engine2 reuse output: '+name
    root.mkdir(parents=True,exist_ok=True)
    # Original evidence is copied byte-for-byte; never presented as a fresh run.
    shutil.copyfile(payload/CACHE_FILES['eng_lists.json'],root/'eng_lists.json')
    shutil.copyfile(payload/CACHE_FILES['r68_engine2_mask.json'],root/'r68_engine2_mask.json')
    assert sha(root/'eng_lists.json')==freeze['shared_cache_sha256']
    scope['ENG']=lists
    receipt=dict(status='PASS_EXPLICIT_ENGINE2_REUSE',arm=arm,queries=20,coverage=coverage,
        computation_executed_this_run=False,loader_executed_this_run=True,
        actual_loader_sha256=verified['loader_sha256'],original_cell32_sha256=ORIGINAL_CELL32_SHA256,
        cached_computation_cell32_sha256=COMPUTATION_CELL32_SHA256,
        cache_freeze_sha256=FREEZE_SHA256,cache_sha256=freeze['shared_cache_sha256'],
        origin_arm=ORIGIN_ARM,origin_notebook=verified['origin']['origin'],origin_version=2,
        both_original_arms_byte_identical=True,selection_by_outcome=False,
        current_payload_manifest_sha256=sha(payload/'launch_manifest.json'),
        computation_payload_manifest_sha256=freeze['payload_manifest_sha256'],
        query_sha256=freeze['query_sha256'],sample_sha256=freeze['sample_sha256'],
        mask_sha256=freeze['mask_sha256'],lookup_sha256=freeze['lookup_sha256'],
        source_sha256=SOURCE_SHA256,copied_original_receipt_sha256=sha(root/'r68_engine2_mask.json'),
        metadata_and_order_preserved=True,remaining_forbidden=0,
        candidate_count=sum(len(r['smiles']) for r in lists.values()),
        original_engine2_key_metric_differences=verified['origin']['official_metric_differs_from_engine2_key'],
        original_metric_duplicates=verified['origin']['official_metric_duplicate_candidates'],
        labels_loaded=False,query_to_identity_mapping_loaded=False,training=False,gpu_used=False)
    (root/'r68_engine2_reuse.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt

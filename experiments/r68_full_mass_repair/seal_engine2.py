"""Independently seal already-computed R68v2 Engine2 outputs, CPU1, no labels.

Reads only immutable v2 payload/run provenance, public query IDs, aggregate
retrieval mask and the two downloaded Engine2 outputs. No selection by outcomes.
"""
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',NUMBA_DISABLE_JIT='1')
import ast,base64,hashlib,importlib.util,json,re,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit

HERE=Path(__file__).resolve().parent
PAYLOAD=HERE/'revisions/v2/upload'
ARMS=('baseline_observer','mass_delta_only')
MANIFEST_SHA='9bcb1446571ec9fc7ed35f723186614128ae33a1246652d9cf721e805068966f'
SOURCE_SHA='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FILES=('eng_lists.json','r68_engine2_mask.json','r68_source_preflight.json',
       'r68_executed_frozen_cells.json','eng/casmi_engine.py','eng/pv.py','eng/pv_fp.py','eng/eng_runner.py')

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def load_module(name):
    spec=importlib.util.spec_from_file_location(name,PAYLOAD/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

def expected_sources():
    outer=read(PAYLOAD/'public_0480.ipynb')
    node=next(n for n in ast.parse(''.join(outer['cells'][11]['source'])).body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
    frozen=json.loads(base64.b64decode(ast.literal_eval(node.value),validate=True))
    cell=''.join(frozen['cells'][32]['source'])
    mask=load_module('engine2_mask')
    patched=mask.patch_engine_cell(cell)
    literal={}
    for node in ast.parse(patched).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('ENG_FILES','_r68_old','_r68_new'):literal[name]=ast.literal_eval(node.value)
    sources=literal['ENG_FILES']
    assert sources['casmi_engine.py'].count(literal['_r68_old'])==1
    sources['casmi_engine.py']=sources['casmi_engine.py'].replace(literal['_r68_old'],literal['_r68_new'])
    writes=[n.value for n in ast.parse(patched).body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
            and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write'
            and len(n.value.args)==1 and isinstance(n.value.args[0],ast.Constant)
            and isinstance(n.value.args[0].value,str) and 'eng_runner.py' in ast.unparse(n.value.func.value)]
    assert len(writes)==1
    sources['eng_runner.py']=writes[0].args[0].value
    return sources,hashlib.sha256(patched.encode()).hexdigest(),mask

def main():
    started=time.monotonic();destination=HERE/'ENGINE2_CACHE_FREEZE.json'
    assert not destination.exists(),'Freeze already exists; preserve immutability'
    assert rdkit.__version__=='2026.03.3',rdkit.__version__
    assert sha(PAYLOAD/'launch_manifest.json')==MANIFEST_SHA
    manifest=read(PAYLOAD/'launch_manifest.json')
    for name,pin in manifest['files'].items():assert sha(PAYLOAD/name)==pin,name
    assert sha(PAYLOAD/'public_0480.ipynb')==SOURCE_SHA
    build=read(HERE/'revisions/v2/BUILD.json')
    launch=read(HERE/'revisions/v2/launch_receipt.json')
    assert build['manifest_sha256']==launch['manifest_sha256']==MANIFEST_SHA
    assert launch['remote_manifest_verified'] is True
    sys.path.insert(0,str(PAYLOAD))
    identity=load_module('component_mask').RetrievalMask(PAYLOAD)
    metric=load_module('metric_key').metric_key
    sample=pd.read_csv(PAYLOAD/'sample.csv',usecols=['molecule_id'],dtype=str)
    query=pq.read_table(PAYLOAD/'queries.parquet',columns=['molecule_id'],use_threads=False).to_pandas()
    assert len(sample)==20 and sample.molecule_id.is_unique and len(query)==75
    ids=set(sample.molecule_id)
    assert set(query.molecule_id.astype(str))==ids
    sources,cell_sha,engine2=expected_sources()
    identity_node=next(n for n in ast.parse(sources['casmi_engine.py']).body
                       if isinstance(n,ast.FunctionDef) and n.name=='canon_key')
    identity_scope={'_g':{}}
    # Execute only the exact, pinned pure identity function, never Engine2 main.
    exec(compile(ast.Module(body=[identity_node],type_ignores=[]),'sealed_engine2_identity_function','exec'),identity_scope)
    engine_key=identity_scope['canon_key']
    results={};objects={};canonical_orders={};all_runtime_files={}
    for arm in ARMS:
        directory=HERE/'output_v2'/arm
        provenance=launch['launches'][arm]
        assert provenance['version']==provenance['version_expected']==2
        assert provenance['ref']==build['launches'][arm]['ref']
        assert provenance['kernel_sha256']==build['launches'][arm]['kernel_sha256']
        assert sha(HERE/'revisions/v2/launch'/arm/'kernel.py')==provenance['kernel_sha256']
        hashes={name:sha(directory/name) for name in FILES}
        all_runtime_files[arm]=hashes
        for name,text in sources.items():
            assert hashes['eng/'+name]==hashlib.sha256(text.encode()).hexdigest(),(arm,name,'runtime source differs')
        pre=read(directory/'r68_source_preflight.json')
        assert pre['status']=='PASS_REAL_EMBEDDED_SOURCE_PREFLIGHT' and pre['source_sha256']==SOURCE_SHA
        assert pre['python']=='3.13.16'
        executed=read(directory/'r68_executed_frozen_cells.json')
        runs=[r for r in executed if r['cell']==32]
        assert len(runs)==1 and runs[0]['executed_sha256']==cell_sha
        assert runs[0]==next(r for r in pre['cells'] if r['cell']==32)
        assert 34 in {r['cell'] for r in executed} and not any(r['cell']>=36 for r in executed)
        receipt=read(directory/'r68_engine2_mask.json')
        assert receipt['status']=='PASS_ENGINE2_RETRIEVAL_MASK'
        assert receipt['mask_sha256']==manifest['files']['reference_mask.json']
        assert receipt['lookup_sha256']==manifest['files']['reference_identity_lookup.parquet']
        assert receipt['source_function_pins']==engine2.FUNCTION_PINS
        assert not receipt['pool_reindexed'] and not receipt['pool_arrays_modified']
        assert receipt['library']['withdrawn_groups_found']==12 and receipt['library']['remaining_forbidden']==0
        assert len(receipt['record_checks'])==20 and all(r['neural_logits_available'] for r in receipt['record_checks'])
        assert all(r['remaining_forbidden']==0 for k in ('windows','index_checks','channel_checks','record_checks','submission_checks') for r in receipt[k])
        assert {r['variant'] for r in receipt['submission_checks']}=={'blend','pv','ours'}
        assert all(r['queries']==20 for r in receipt['submission_checks'])
        lists=read(directory/'eng_lists.json');objects[arm]=lists
        assert set(lists)==ids and len(lists)==20
        coverage=engine2.audit_engine2_coverage(dict(te=query,ENG=lists),directory/'r68_engine2_mask.json')
        canonical_orders[arm]={};count=0;lengths=[];metric_differences=0;metric_duplicates=0
        for mid,record in lists.items():
            assert set(record)=={'smiles','keys'}
            smis,keys=record['smiles'],record['keys']
            assert isinstance(smis,list) and isinstance(keys,list) and 1<=len(smis)==len(keys)<=40
            assert all(isinstance(s,str) and s and ';' not in s for s in smis)
            assert all(isinstance(k,str) and re.fullmatch('[A-Z]{14}',k) for k in keys)
            assert len(set(keys))==len(keys)
            assert [engine_key(s) for s in smis]==keys,(arm,'stored Engine2 key differs from exact source function')
            recomputed=[metric(s) for s in smis]
            assert all(recomputed),(arm,'candidate metric identity unavailable')
            metric_differences+=sum(a!=b for a,b in zip(recomputed,keys))
            metric_duplicates+=len(recomputed)-len(set(recomputed))
            assert not any(identity.forbidden(s,k) for s,k in zip(smis,keys)),(arm,'forbidden candidate')
            canonical_orders[arm][mid]=recomputed
            count+=len(smis);lengths.append(len(smis))
        log=(directory/'r68_full_base.log').read_text(encoding='utf-8')
        assert 'PIPELINE CELL 32 DONE' in log and 'PIPELINE CELL 34 START' in log
        assert 'Unidentifiable recovered structure; refusing silent acceptance' in log
        assert 'PIPELINE CELL 36 START' not in log
        results[arm]=dict(origin=provenance['ref'],version=2,kernel_sha256=provenance['kernel_sha256'],
            downloaded_root=str(directory),files=hashes,engine2_status=receipt['status'],coverage=coverage,
            queries=20,candidates_in_export=count,min_length=min(lengths),max_length=max(lengths),
            remaining_forbidden=0,stored_engine2_key_mismatches=0,metadata_alignment=True,
            official_metric_differs_from_engine2_key=metric_differences,
            official_metric_duplicate_candidates=metric_duplicates,
            identity_contract='Stored keys match exact E.canon_key; metric identities audited separately; no list changed',
            source_cell32_sha256=cell_sha,engine1_not_started=True,
            full_pipeline_failed_later_at='PubChem retrieval identity guard',
            log_sha256=sha(directory/'r68_full_base.log'))
    byte_equal=all_runtime_files[ARMS[0]]['eng_lists.json']==all_runtime_files[ARMS[1]]['eng_lists.json']
    object_equal=objects[ARMS[0]]==objects[ARMS[1]]
    query_order_equal=list(objects[ARMS[0]])==list(objects[ARMS[1]])
    metric_order_equal=canonical_orders[ARMS[0]]==canonical_orders[ARMS[1]]
    source_equal=all(all_runtime_files[ARMS[0]][name]==all_runtime_files[ARMS[1]][name] for name in FILES if name.startswith('eng/'))
    equal=byte_equal and object_equal and query_order_equal and metric_order_equal and source_equal
    result=dict(status='PASS_SHARED_ENGINE2_CACHE_FREEZE' if equal else 'BLOCKED_ARMS_DIFFER',
        utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started,script_sha256=sha(Path(__file__)),
        payload_manifest_sha256=MANIFEST_SHA,source_sha256=SOURCE_SHA,rdkit=rdkit.__version__,
        run_provenance_sha256=sha(HERE/'revisions/v2/launch_receipt.json'),build_sha256=sha(HERE/'revisions/v2/BUILD.json'),
        query_sha256=manifest['files']['queries.parquet'],sample_sha256=manifest['files']['sample.csv'],
        mask_sha256=manifest['files']['reference_mask.json'],lookup_sha256=manifest['files']['reference_identity_lookup.parquet'],
        arms=results,comparison=dict(bytes_equal=byte_equal,parsed_objects_equal=object_equal,
           query_order_equal=query_order_equal,metric_candidate_order_equal=metric_order_equal,source_bytes_equal=source_equal),
        shared_cache_sha256=all_runtime_files[ARMS[0]]['eng_lists.json'] if equal else None,
        canonical_cache_sha256=hashlib.sha256(canonical(objects[ARMS[0]])).hexdigest() if equal else None,
        selection_by_outcome=False,labels_loaded=False,query_to_identity_mapping_loaded=False,
        gpu_used=False,cpu_threads=1,cache_arrays_loaded=False,training=False,
        reuse_contract=['Only byte-identical verified Engine2 output may be shared by both arms',
                       'Preserve every original field and candidate order; never reconstruct predictions',
                       'Require identical query/sample/mask/lookup hashes and source computation pins',
                       'Declare cached origin v2 and distinguish computation source from cache loader',
                       'Runtime must recheck cache hash, IDs, coverage and forbidden identities',
                       'No new inference of Engine2 weights or unseen-molecule generalization is claimed'])
    checks=HERE/'checks';checks.mkdir(exist_ok=True)
    (checks/'ENGINE2_CACHE_SEAL_RESULT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if equal:destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],candidates=results[ARMS[0]]['candidates_in_export'],
        comparison=result['comparison'],cache_sha256=result['shared_cache_sha256'],seconds=result['seconds'],freeze=str(destination) if equal else None),indent=2))
    if not equal:raise SystemExit(2)
if __name__=='__main__':main()

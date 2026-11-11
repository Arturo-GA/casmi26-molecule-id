"""Static source and label-free query contract; no embedded code is executed."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ast
import base64
import hashlib
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.stdout.reconfigure(encoding='utf-8')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R49 = ROOT/'experiments/r49_tims_public_reliability'
R48 = ROOT/'experiments/r48_public_base_transfer'
BASE = ROOT/'submissions/public_base_0480_ensemble'
OLD = ROOT/'research/review_20261101/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill.ipynb'
NEW = ROOT/'research/review_20261103/alexchilton_0480/casmi26-lb-0-480-neural-ensemble.ipynb'

def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''): h.update(block)
    return h.hexdigest()
def textsha(s): return hashlib.sha256(s.encode()).hexdigest()
def save(p, obj):
    data = json.dumps(obj, indent=2, ensure_ascii=False) + '\n'
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(data, encoding='utf-8')
    for attempt in range(6):
        try: os.replace(tmp, p); return
        except PermissionError:
            if attempt == 5: raise
            time.sleep(.15 * (attempt+1))
def state(stage, **kw):
    save(HERE/'state.json', dict(experiment='R61', stage=stage, updated_utc=utc(),
        pid=os.getpid(), active_process=stage not in ('INPUT_AND_SOURCE_CONTRACT_READY','FAILED'), **kw))
def cycle(stage, active):
    path=ROOT/'experiments/research_cycle_20261104.json'
    c=read(path)
    c.update(current_experiment='R61',active_state='experiments/r61_full_base_contract/state.json',
             active_process=active,updated_utc=utc(),automation_status='PAUSED')
    c['coordinator']=dict(experiment='R61',script='experiments/r61_full_base_contract/prepare_contract.py',
                          pid=os.getpid(),receipt='experiments/r61_full_base_contract/RUN_RECEIPT.json',active=active)
    entry=next((v for v in c['experiments'] if v['id']=='R61'),None)
    if entry is None:
        entry=dict(id='R61',eta_minutes=[30,60],purpose='Full-base source, domain and exposure contract; technical bridge inputs',gpu=False)
        c['experiments'].append(entry)
    entry['stage']=stage
    if not active:
        c['next_action']='R61_REVIEW_EXPOSURE_AND_MASKING_THEN_FULL_BASE_TECHNICAL_PREFLIGHT'
    save(path,c)
def cells(path):
    return {i: ''.join(c['source']) for i,c in enumerate(read(path)['cells']) if c['cell_type']=='code'}
def literals(source):
    result = {}; modules = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets)!=1: continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            try: result[target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id=='MODULES':
            modules[ast.literal_eval(target.slice)] = ast.literal_eval(node.value)
    result['MODULES'] = modules
    return result

def source_contract():
    state('AUDITING_PINNED_PUBLIC_SOURCE')
    a,b=cells(OLD),cells(NEW); assert len(a)==len(b)==13
    pairs=list(zip(sorted(a),sorted(b)))
    changed=[(x,y) for x,y in pairs if a[x]!=b[y]]
    assert changed==[(11,12),(13,14)], changed
    constants=literals(b[11]); modules=constants['MODULES']
    assert len(modules)==8
    out=HERE/'source';out.mkdir(exist_ok=True)
    for name,source in modules.items():
        assert Path(name).name==name
        assert textsha(source)==constants['MODULE_SHA256'][name],name
        compile(source,name,'exec')
        (out/name).write_text(source,encoding='utf-8')
    frozen=base64.b64decode(constants['FROZEN_B64'],validate=True)
    assert hashlib.sha256(frozen).hexdigest()==constants['FROZEN_SHA256']
    json.loads(frozen)
    (out/'frozen_0465.ipynb').write_bytes(frozen)
    kernel=literals((BASE/'kernel.py').read_text(encoding='utf-8'))
    assert kernel['SOURCE_0480_SHA256']==sha(NEW)
    assert kernel['PUBLIC_SHA256']==sha(OLD)
    # PATCH is json.loads of one literal string in the generated wrapper.
    patch_node=next(n for n in ast.parse((BASE/'kernel.py').read_text(encoding='utf-8')).body
                    if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PATCH')
    assert isinstance(patch_node.value,ast.Call) and ast.unparse(patch_node.value.func)=='json.loads'
    patches=json.loads(ast.literal_eval(patch_node.value.args[0]))
    for x,y in changed:
        p=patches[str(x)]; payload=base64.b64decode(p['b64'],validate=True)
        assert payload.decode()==b[y] and hashlib.sha256(payload).hexdigest()==p['sha256']
    pins=read(R48/'PUBLIC_MODEL_PINS.json'); assert pins==constants['MODEL_PINS']
    for name,digest in pins.items(): assert sha(R48/'cache/public_bundle'/name)==digest,name
    second=R48/'cache/public0480/ours_bundle/final_model.pt'
    assert sha(second)=='c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
    source=dict(utc=utc(),status='STATIC_SOURCE_MATCH',source_0479_sha256=sha(OLD),
        source_0480_sha256=sha(NEW),changed_cells=changed,unchanged_code_cells=11,
        wrapper_sha256=sha(BASE/'kernel.py'),frozen_sha256=constants['FROZEN_SHA256'],
        module_sha256=constants['MODULE_SHA256'],public_model_pins=pins,
        second_model_sha256=sha(second),embedded_code_executed=False,
        full_runtime_verified=False,public_lb_score_from_previous_receipt=.480)
    save(HERE/'SOURCE_CONTRACT.json',source)
    metadata=read(BASE/'kernel-metadata.json')
    save(HERE/'LOCAL_ASSET_MATRIX.json',dict(utc=utc(),
        dataset_sources=metadata['dataset_sources'],kernel_sources=metadata['kernel_sources'],
        competition_sources=metadata['competition_sources'],
        locally_verified=['two neural checkpoints','eight outer modules','embedded frozen source','official query schema'],
        remote_preflight_pending=['complete embedded dataset closure','FPNet variants and engine2 ranker inputs',
            'PubChem pool and popularity assets','ICEBERG and GLACIER packages/checkpoints/runtime',
            'external library supplement and NP table'],
        note='Attachment declarations and local source hashes do not prove remote runtime availability.'))

def input_contract():
    state('PACKING_PUBLIC_COLUMNS_ONLY')
    panel=read(R49/'PANEL_FREEZE.json');run=read(R49/'RUN_FREEZE.json')
    check=[R49/'inputs/queries.npz',R49/'inputs/source_query_records.parquet']
    for p in check: assert sha(p)==run['files'][p.relative_to(ROOT).as_posix()],p.name
    q=np.load(check[0],allow_pickle=False)
    rows=q['source_row'].astype(np.int64);groups=q['query'].astype(np.int64);outer=q['outer_indices']
    assert len(rows)==1393 and len(outer)==panel['queries']==312
    assert len(set(rows.tolist()))==len(rows) and set(groups.tolist())==set(range(312))
    raw=pq.read_table(check[1],use_threads=False).to_pandas().set_index('row_id')
    assert set(raw.index)==set(rows.tolist())
    schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow
    columns=[n for n in schema.names if n not in ('molecule_id','spectrum_id')]
    forbidden={'normalized_smiles','inchikey','inchikey14','molecular_formula','precursor_error_ppm','ingest_lib'}
    assert not set(columns)&forbidden
    pf=pq.ParquetFile(ROOT/'data/train.parquet');wanted=set(rows.tolist());found={};offset=0
    for gi in range(pf.num_row_groups):
        count=pf.metadata.row_group(gi).num_rows
        take=sorted(r for r in wanted if offset<=r<offset+count)
        if take:
            t=pf.read_row_group(gi,columns=columns,use_threads=False).take(pa.array([r-offset for r in take],type=pa.int64()))
            found.update(zip(take,t.to_pylist()))
        offset+=count
    assert set(found)==wanted
    ids=['R61T_'+textsha('R61|'+str(int(i)))[:18] for i in outer]
    records=[];shared=[c for c in raw.columns if c in columns]
    for rid,qi in zip(rows,groups):
        row=found[int(rid)]
        for col in shared:
            old=raw.loc[int(rid),col]; new=row[col]
            if isinstance(new,list): assert np.array_equal(old,new,equal_nan=True),(rid,col)
            elif old is None or new is None: assert old is None and new is None,(rid,col)
            elif isinstance(new,(float,int)): assert np.isclose(old,new,equal_nan=True,rtol=0,atol=0),(rid,col)
            else: assert old==new,(rid,col)
        records.append(dict(molecule_id=ids[int(qi)],spectrum_id='R61S_'+textsha('R61|row|'+str(int(rid)))[:20],**row))
    table=pa.Table.from_pylist(records,schema=schema)
    out=HERE/'inputs';out.mkdir(exist_ok=True)
    pq.write_table(table,out/'queries_312.parquet')
    frame=table.to_pandas()
    assert frame.spectrum_id.is_unique and frame.molecule_id.nunique()==312
    bucket={}
    for mid,g in frame.groupby('molecule_id',sort=False):
        modes=set(g.ionization_mode.astype(str).str.lower())
        assert modes<={'positive','negative'},modes
        bucket[mid]='both' if len(modes)>1 else next(iter(modes))
    order=lambda mid:textsha('R61-smoke-611|'+mid)
    selected=[]
    for name in ('both','negative','positive'):
        selected.extend(sorted([mid for mid in ids if bucket[mid]==name],key=order)[:4])
    selected.extend([mid for mid in sorted(ids,key=order) if mid not in selected][:12-len(selected)])
    assert len(selected)==len(set(selected))==12
    subset=table.filter(pc.is_in(table['molecule_id'],value_set=pa.array(selected)))
    pq.write_table(subset,out/'queries_smoke12.parquet')
    for suffix,mids in [('312',ids),('smoke12',selected)]:
        pd.DataFrame(dict(molecule_id=mids,smiles=['']*len(mids))).to_csv(out/f'sample_{suffix}.csv',index=False)
    save(HERE/'SOURCE_ROW_ALIGNMENT.json',dict(query_ids=ids,outer_indices=outer.tolist(),
        source_rows=rows.tolist(),query_indices=groups.tolist(),alignment_only=True))
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    report=dict(utc=utc(),status='QUERY_INPUTS_FROZEN_NO_OUTCOME_SELECTION',queries=312,spectra=len(records),
        columns=schema.names,source_shared_columns_replayed=shared,source_records_replayed=len(records),
        smoke_selection='up to4/both,negative,positive then deterministic hash fill; no outcomes',
        smoke_ids=selected,smoke_spectra=len(subset),polarity_buckets={b:list(bucket.values()).count(b) for b in sorted(set(bucket.values()))},
        precursor_mz_range=[float(frame.precursor_mz.min()),float(frame.precursor_mz.max())],
        collision_energy_units=frame.collision_energy_orig_units.fillna('MISSING').value_counts().to_dict(),
        files=files,exposure='already-observed R49 development; final public weights exposed',
        rare_queries_from_prior_panel_manifest=panel['rare_queries'],
        inherited_view_selection='R47/R49 at most6 selected records; not all available records per identity',
        true_structure_or_key_read=False,ranking_outcomes_read=False,sealed_reserves_read=False,
        synthetic_spectrum_generation=False,whole_base_execution=False)
    save(HERE/'INPUT_CONTRACT.json',report)

def main():
    start=time.monotonic()
    assert not (HERE/'RUN_RECEIPT.json').exists(),'Never restart completed/preexisting coordinator'
    assert shutil.disk_usage(ROOT).free/2**30>=20
    save(HERE/'RUN_RECEIPT.json',dict(utc=utc(),pid=os.getpid(),cpu_threads=1,gpu=False))
    cycle('PREPARING_INPUT_AND_SOURCE_CONTRACT',True)
    sources=[HERE/'PROTOCOL.txt',Path(__file__),OLD,NEW,BASE/'kernel.py',BASE/'kernel-metadata.json',
        R48/'PUBLIC_MODEL_PINS.json',R49/'PANEL_FREEZE.json',R49/'RUN_FREEZE.json',
        R49/'inputs/queries.npz',R49/'inputs/source_query_records.parquet',ROOT/'data/train.parquet',ROOT/'data/test.parquet']
    save(HERE/'SOURCE_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in sources}))
    source_contract();input_contract()
    for rel,digest in read(HERE/'SOURCE_FREEZE.json')['files'].items():assert sha(ROOT/rel)==digest,rel
    report=dict(utc=utc(),status='INPUT_AND_SOURCE_CONTRACT_READY',seconds=time.monotonic()-start,
        source_unchanged=True,free_disk_gib=shutil.disk_usage(ROOT).free/2**30,
        model_fitting=False,gpu_used=False,remote_job=False,submission=False,sealed_reserves_opened=False,
        next_action='REVIEW_EXPOSURE_AND_MASKING_CONTRACT_THEN_FULL_BASE_TECHNICAL_PREFLIGHT')
    save(HERE/'PREPARATION_RESULT.json',report)
    state(report['status'],seconds=report['seconds'])
    cycle(report['status'],False)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n'+utc()+' R61-A input/source contract ready: exact0.480 source pins,312observed timsTOF queries,12query metadata-only smoke. No full runtime/fit/GPU/submission/reserve. Mask/exposure and remote preflight still pending.\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        failure=traceback.format_exc();state('FAILED',error=failure)
        cycle('FAILED_PREPARATION',False)
        save(HERE/'FAILURE.json',dict(utc=utc(),error=failure));raise

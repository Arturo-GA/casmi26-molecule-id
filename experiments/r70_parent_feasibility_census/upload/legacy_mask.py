"""Custodian-side reference removal. Never export identities to teacher packets."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_lookup=None;_blocked=None;_metric_aliases={};_smiles_aliases={}
def configuration():
    global _lookup,_blocked,_metric_aliases,_smiles_aliases
    if _lookup is None:
        source=Path(os.environ['R61_PAYLOAD'])
        rows=pq.read_table(source/'reference_identity_lookup.parquet',use_threads=False).to_pylist()
        _lookup={r['normalized_smiles']:r['group_token'] for r in rows}
        spec=json.loads((source/'reference_mask.json').read_text())
        _blocked=set(spec['blocked_group_tokens'])
        _metric_aliases=spec['metric_alias_groups'];_smiles_aliases=spec['explicit_smiles_aliases']
        assert len(_blocked)==spec['group_count'] and spec['query_count']==312
    return _lookup,_blocked

def expected_count():
    return len(configuration()[1])


def blocked_smiles(values):
    lookup,blocked=configuration();memo={};seen=set();computed=0
    from metric_key import metric_key
    for s in set(map(str,values)):
        tokens=set(_smiles_aliases.get(hashlib.sha256(s.encode()).hexdigest(),[]))
        group=lookup.get(s)
        if group is not None:tokens.add(group)
        else:
            key=metric_key(s);computed+=1
            assert key,'Cannot identify reference; do not silently allow it'
            tokens.update(_metric_aliases.get(hashlib.sha256(key.encode()).hexdigest(),[]))
        found=tokens & blocked
        memo[s]=bool(found);seen.update(found)
    return np.array([memo[str(s)] for s in values],bool),len(seen),computed


def spans(keep):
    padded=np.r_[False,np.asarray(keep,bool),False].astype(np.int8)
    return zip(np.flatnonzero(np.diff(padded)==1),np.flatnonzero(np.diff(padded)==-1))

def compact_arrays(off,mz,it,keep,inplace=False):
    """Preserve row order and exact retained peak bytes; bounded temporary memory."""
    keep=np.asarray(keep,bool);assert len(off)==len(keep)+1 and off[0]==0 and off[-1]==len(mz)==len(it)
    assert np.all(np.diff(off)>=0) and keep.any()
    newoff=np.r_[0,np.cumsum(np.diff(off)[keep],dtype=np.int64)];total=int(newoff[-1])
    a=mz if inplace else np.empty(total,mz.dtype);b=it if inplace else np.empty(total,it.dtype)
    dest=0
    for lo,hi in spans(keep):
        begin,end=int(off[lo]),int(off[hi])
        for start in range(begin,end,1<<20):
            stop=min(end,start+(1<<20));n=stop-start
            # Explicit copies ensure overlapping in-place slices cannot corrupt the source.
            a[dest:dest+n]=mz[start:stop].copy();b[dest:dest+n]=it[start:stop].copy();dest+=n
    assert dest==total
    return newoff,a[:total],b[:total]

def record(channel,data):
    out=Path(os.environ.get('R61_AUDIT_DIR','/kaggle/working'))
    out.mkdir(parents=True,exist_ok=True)
    (out/('r61_reference_'+channel+'.json')).write_text(json.dumps(data,indent=2))
    print('R61 REFERENCE MASK',channel,json.dumps(data),flush=True)

def mask_engine2(library,pool):
    n=len(library['smi']);mask,seen,computed=blocked_smiles(library['smi'])
    assert seen==expected_count() and mask.sum()>=expected_count()
    keep=~mask;out={}
    for k,v in library.items():
        if k in ('off','mz','it'):continue
        assert isinstance(v,np.ndarray) and len(v)==n,k
        out[k]=v[keep]
    out['off'],out['mz'],out['it']=compact_arrays(library['off'],library['mz'],library['it'],keep,inplace=True)
    assert not blocked_smiles(out['smi'])[0].any()
    record('engine2',dict(status='PASS',rows_before=n,removed=int(mask.sum()),rows_after=int(keep.sum()),identities_removed=seen,uncached_normalizations=computed,candidate_catalogue_count=len(pool['smiles']),candidate_catalogue_built_before_mask=True,remaining_forbidden=0))
    return out

def mask_cache(path,blocked_sid):
    path=Path(path);table=pq.read_table(path/'spec_meta.parquet',use_threads=False)
    mask=np.isin(table.column('sid').to_numpy(),blocked_sid);keep=~mask;n=len(table)
    off=np.load(path/'spec_off.npy',mmap_mode='r');new_off=np.r_[0,np.cumsum(np.diff(off)[keep],dtype=np.int64)]
    # Generated caches only. Never replace mounted dataset files or catalogue symlinks.
    for name in ('spec_mz.npy','spec_it.npy'):
        old=path/name;assert not old.is_symlink()
        values=np.load(old,mmap_mode='r');tmp=path/(name+'.r61.npy')
        out=np.lib.format.open_memmap(tmp,mode='w+',dtype=values.dtype,shape=(int(new_off[-1]),));dest=0
        for lo,hi in spans(keep):
            begin,end=int(off[lo]),int(off[hi])
            for start in range(begin,end,1<<20):
                stop=min(end,start+(1<<20));size=stop-start;out[dest:dest+size]=values[start:stop]
                assert np.array_equal(out[dest:dest+size],values[start:stop]);dest+=size
        assert dest==len(out);out.flush();del out,values
        os.replace(tmp,old)
    del off
    assert not (path/'spec_off.npy').is_symlink() and not (path/'spec_meta.parquet').is_symlink()
    np.save(path/'spec_off.npy',new_off)
    filtered=table.filter(pa.array(keep));pq.write_table(filtered,path/'spec_meta.parquet')
    assert not np.isin(filtered.column('sid').to_numpy(),blocked_sid).any()
    assert np.array_equal(filtered.column('n_clean').to_numpy(),np.diff(new_off))
    return dict(rows_before=n,removed=int(mask.sum()),rows_after=len(filtered),retained_peaks=int(new_off[-1]),remaining_forbidden=0)

def mask_main_caches(scope):
    base=Path('work');st=pq.read_table(base/'train_structs.parquet',columns=['sid','smiles'],use_threads=False)
    mask,seen,computed=blocked_smiles(st.column('smiles').to_pylist());assert seen==expected_count()
    blocked_sid=st.column('sid').to_numpy()[mask];state=scope['_EXTERNAL_REFERENCE_STATE']
    assert state['path'] is not None and not state['error'],'Original external reference stage failed'
    original_base_rows=state['base_rows'];original_added=state['added']
    external=mask_cache(state['path'],blocked_sid);main=mask_cache(base,blocked_sid)
    assert main['rows_before']==original_base_rows and external['rows_before']==original_base_rows+original_added
    state['base_rows']=main['rows_after'];state['added']=external['rows_after']-main['rows_after']
    assert 0<=state['added']<=original_added
    # Recalculate the displayed number of retained external structure IDs.
    ext=pq.read_table(Path(state['path'])/'spec_meta.parquet',columns=['sid'],use_threads=False)
    state['keys']=len(set(ext.column('sid').slice(main['rows_after']).to_pylist()))
    record('main',dict(status='PASS',main=main,external=external,identities_removed=seen,uncached_normalizations=computed,candidate_catalogue_unchanged=True,train_structure_rows=len(st),remaining_forbidden=0))

def patch_engine_cell(code):
    needle='for _n, _src in ENG_FILES.items():'
    insert="""_mask_old = '    del L["ik"], L["smi"]'
_mask_new = '    from mask_references import mask_engine2\\n    L = mask_engine2(L, POOL)\\n' + _mask_old
assert ENG_FILES['casmi_engine.py'].count(_mask_old) == 1
ENG_FILES['casmi_engine.py'] = ENG_FILES['casmi_engine.py'].replace(_mask_old, _mask_new)
"""
    assert code.count(needle)==1
    return code.replace(needle,insert+needle)

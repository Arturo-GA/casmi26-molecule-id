"""Query-only coarse PubChem retrieval. No answer access or model updates."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import gzip,hashlib,importlib.util,json,shutil,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
EXPECTED_INPUT_JSON = '{"manifest_sha256":"9dbbadacc4da776e4a5644417a946eaeb96f6f654c1b7875a9396b20ccc95393"}'

def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8')
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def observed_windows(mass,queries):
    selected=[]
    for query in queries:
        chunks=[]
        assert set(query)=={'molecule_id','neutral','precursor'}
        assert len(query['neutral'])==len(query['precursor'])>0
        for neutral,precursor in zip(query['neutral'],query['precursor']):
            assert np.isfinite(neutral) and np.isfinite(precursor) and precursor>0
            delta=precursor*20e-6
            lo=int(np.searchsorted(mass,neutral-delta,'left'));hi=int(np.searchsorted(mass,neutral+delta,'right'))
            if lo:assert mass[lo-1]<neutral-delta
            if hi<len(mass):assert mass[hi]>neutral+delta
            chunks.append(np.arange(lo,hi,dtype=np.int64))
        selected.append(np.unique(np.concatenate(chunks)))
    return selected

def choose_beam(source_rows,primary,prior,ppm,valid):
    eligible=np.flatnonzero(valid)
    flags=np.zeros(len(source_rows),dtype=np.uint8)
    for value,width,flag in [(primary,2048,1),(prior,128,2),(-ppm,128,4)]:
        order=eligible[np.lexsort((source_rows[eligible],-value[eligible]))]
        flags[order[:width]]|=flag
    selected=np.flatnonzero(flags)
    return selected,flags[selected]

def main():
    started=time.monotonic();out=Path('/kaggle/working');assert shutil.disk_usage(out).free>=4*1024**3
    expected_input=json.loads(EXPECTED_INPUT_JSON)
    matches=list(Path('/kaggle/input').rglob('R58_INPUT_MANIFEST.json'));assert len(matches)==1
    inputs=matches[0].parent;assert sha(matches[0])==expected_input['manifest_sha256']
    manifest=json.loads(matches[0].read_text())
    for name,digest in manifest['files'].items():assert sha(inputs/name)==digest,name
    queries=json.loads((inputs/'queries.json').read_text());assert len(queries)==512
    query=loadz(inputs/'query_logits.npz');expected=json.loads((inputs/'EXPECTED_SOURCE.json').read_text())
    fixture=loadz(inputs/'r57_fixture.npz')
    assert query['pretrained'].shape==query['scratch'].shape==query['acquisition'].shape==(512,4096)
    assert np.array_equal(query['query_ids'],np.asarray([q['molecule_id'] for q in queries],dtype=str))
    assert sorted(query['permutation'].tolist())==list(range(512)) and np.all(query['permutation']!=np.arange(512))
    index_paths=[p for p in Path('/kaggle/input').rglob('INDEX.json') if (p.parent/'fingerprint_index.py').exists()]
    assert len(index_paths)==1;root=index_paths[0].parent
    assert sha(root/'INDEX.json')==expected['index_sha256'] and sha(root/'fingerprint_index.py')==expected['reader_sha256']
    index=json.loads((root/'INDEX.json').read_text())
    for name,rec in index['containers'].items():assert (root/name).stat().st_size==rec['bytes'],name
    arrays={}
    for name,rec in expected['tier_files'].items():
        p=root/'casmi26-pubchem-tier'/name;assert p.stat().st_size==rec['bytes'];arrays[name]=np.load(p,mmap_mode='r',allow_pickle=False)
    spec=importlib.util.spec_from_file_location('public_fp_reader',root/'fingerprint_index.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    reader=module.FingerprintIndex(root,collection='pubchem')
    packed,formulas,status=reader.get(fixture['source_rows'],view='public')
    assert np.array_equal(packed,fixture['packed']) and np.array_equal(formulas,fixture['formulas']) and np.array_equal(status,fixture['status'])
    public_bits=fixture['fp_bits'];positions=np.flatnonzero(public_bits<4096);own_bits=public_bits[positions]
    assert len(positions)==1464 and len(np.unique(own_bits))==1464
    import torch
    assert torch.cuda.is_available(),'GPU is required for this frozen coarse implementation'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def weights(q):
        return np.column_stack([query['pretrained'][q,own_bits],query['prior'][own_bits],query['acquisition'][q,own_bits],
            query['pretrained'][int(query['permutation'][q]),own_bits],query['scratch'][q,own_bits]]).astype(np.float64)
    x=np.unpackbits(packed[:64],axis=1,count=len(public_bits),bitorder='big')[:,positions].astype(np.float64)
    w=weights(0);reference=x@w
    with torch.inference_mode():observed=(torch.from_numpy(x).cuda()@torch.from_numpy(w).cuda()).cpu().numpy()
    error=float(np.max(abs(reference-observed)));assert error<=1e-7,error
    np.savez_compressed(out/'numerical_fixture.npz',bits=x.astype(np.uint8),weights=w,cpu=reference,gpu=observed)
    save(out/'PREFLIGHT.json',dict(utc=utc(),cpu_gpu_max_abs_error=error,source_fixtures_exact=len(packed),gpu=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,cpu_threads=1,gpu_memory_cap_gib=6,full_source_hashes_inherited_from_R57=True,
        full_source_hashes_recomputed_here=False,input_manifest_sha256=sha(matches[0]),labels_read=False))
    mass=arrays['pc_mass.npy'];off=arrays['pc_off.npy'];buf=arrays['pc_smiles.npy']
    assert len(mass)==105875489 and len(off)==len(mass)+1 and off[0]==0 and off[-1]==len(buf)
    windows=observed_windows(mass,queries);unique=np.unique(np.concatenate(windows))
    counts=np.asarray([len(a) for a in windows],dtype=np.int64);offsets=np.r_[0,np.cumsum(counts)]
    if len(unique)>8000000 or offsets[-1]>12000000:
        save(out/'RESOURCE_STOP.json',dict(unique_rows=len(unique),query_rows=int(offsets[-1]),no_truncation=True));return
    window_indices=np.concatenate([np.searchsorted(unique,a) for a in windows]).astype(np.int32)
    del windows
    cache=out/'r58_cache';cache.mkdir(exist_ok=True)
    partial=np.lib.format.open_memmap(cache/'partial_packed.npy',mode='w+',dtype=np.uint8,shape=(len(unique),183))
    valid=np.lib.format.open_memmap(cache/'source_valid.npy',mode='w+',dtype=np.uint8,shape=(len(unique),))
    np.save(cache/'source_rows.npy',unique,allow_pickle=False)
    np.savez_compressed(cache/'windows.npz',indices=window_indices,offsets=offsets)
    decode_start=time.monotonic();batch=8192
    for a in range(0,len(unique),batch):
        b=min(a+batch,len(unique));p,_,s=reader.get(unique[a:b],view='public')
        small=np.unpackbits(p,axis=1,count=len(public_bits),bitorder='big')[:,positions]
        partial[a:b]=np.packbits(small,axis=1,bitorder='big');valid[a:b]=(s==0).astype(np.uint8)
        if a==0 or b==len(unique) or (a//batch)%32==0:
            partial.flush();valid.flush()
            save(out/'decode_progress.json',dict(utc=utc(),stage='DECODING_PUBLIC_FEATURES',committed_rows=b,total_rows=len(unique),seconds=time.monotonic()-decode_start))
            print('DECODE',b,'/',len(unique),'seconds',round(time.monotonic()-decode_start,1),flush=True)
    partial.flush();valid.flush();decode_seconds=time.monotonic()-decode_start
    all_scores=np.lib.format.open_memmap(cache/'coarse_scores.npy',mode='w+',dtype=np.float64,shape=(int(offsets[-1]),5))
    proposal_ids=[];proposal_flags=[];proposal_offsets=[0];score_start=time.monotonic()
    for q,item in enumerate(queries):
        a,b=map(int,offsets[q:q+2]);ids=window_indices[a:b];w_tensor=torch.from_numpy(weights(q)).cuda()
        with torch.inference_mode():
            for lo in range(0,len(ids),batch):
                hi=min(lo+batch,len(ids));features=np.unpackbits(np.asarray(partial[ids[lo:hi]]),axis=1,bitorder='big').astype(np.float64)
                all_scores[a+lo:a+hi]=(torch.from_numpy(features).cuda()@w_tensor).cpu().numpy()
        nm=np.asarray(item['neutral'],float);pre=np.asarray(item['precursor'],float)
        ppm=np.min(abs(np.asarray(mass[unique[ids]])[:,None]-nm[None,:])/pre[None,:]*1e6,axis=1)
        picks,flags=choose_beam(unique[ids],all_scores[a:b,0],all_scores[a:b,1],ppm,np.asarray(valid[ids],bool))
        proposal_ids.extend(ids[picks].tolist());proposal_flags.extend(flags.tolist());proposal_offsets.append(len(proposal_ids))
        if q%32==0 or q==len(queries)-1:
            all_scores.flush();save(out/'score_progress.json',dict(utc=utc(),queries_done=q+1,queries_total=len(queries),seconds=time.monotonic()-score_start))
            print('SCORE',q+1,'/',len(queries),'seconds',round(time.monotonic()-score_start,1),flush=True)
    all_scores.flush();assert np.isfinite(all_scores).all()
    proposal_ids=np.asarray(proposal_ids,dtype=np.int32);proposal_rows=np.unique(unique[proposal_ids])
    proposed_local=np.searchsorted(proposal_rows,unique[proposal_ids]).astype(np.int32)
    np.savez_compressed(out/'proposals.npz',source_rows=proposal_rows,indices=proposed_local,offsets=np.asarray(proposal_offsets,dtype=np.int64),
        flags=np.asarray(proposal_flags,dtype=np.uint8),query_ids=query['query_ids'],masses=np.asarray(mass[proposal_rows],float))
    with gzip.open(out/'proposal_structures.jsonl.gz','wt',encoding='utf8',newline='\n',compresslevel=6) as f:
        for i,row in enumerate(proposal_rows):
            row=int(row);start,end=int(off[row]),int(off[row+1]);assert 0<=start<end<=len(buf)
            f.write(json.dumps(dict(index=i,source_row=row,mass=float(mass[row]),smiles=bytes(buf[start:end]).decode('ascii')),separators=(',',':'))+'\n')
    np.savez_compressed(out/'coarse_scores.npz',scores=np.asarray(all_scores),window_indices=window_indices,offsets=offsets,source_rows=unique,
        valid=np.asarray(valid),names=np.asarray(['pretrained','frequency_prior','acquisition','permuted','scratch'],dtype=str),query_ids=query['query_ids'])
    names=['PREFLIGHT.json','numerical_fixture.npz','proposals.npz','proposal_structures.jsonl.gz','coarse_scores.npz']
    report=dict(status='QUERY_ONLY_COARSE_PROPOSALS_FROZEN',utc=utc(),seconds=time.monotonic()-started,decode_seconds=decode_seconds,
        score_seconds=time.monotonic()-score_start,queries=len(queries),unique_window_rows=len(unique),query_window_rows=int(offsets[-1]),
        proposal_unique_rows=len(proposal_rows),proposal_query_rows=len(proposal_ids),invalid_source_rows=int((np.asarray(valid)==0).sum()),
        gpu=torch.cuda.get_device_name(0),peak_gpu_gib=float(torch.cuda.max_memory_allocated()/1024**3),labels_read=False,new_submission=False,
        model_updates=0,files={n:dict(bytes=(out/n).stat().st_size,sha256=sha(out/n)) for n in names})
    save(out/'COARSE_COMPLETE.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()

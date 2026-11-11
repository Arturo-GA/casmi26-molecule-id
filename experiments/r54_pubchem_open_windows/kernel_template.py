"""Public-source mass retrieval. Contains no answer keys, formulae or model weights."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import gzip,hashlib,json,shutil,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

QUERY_JSON = '__QUERY_JSON_PLACEHOLDER__'
SOURCE_EXPECTED_BYTES = {'pc_mass.npy':847004040,'pc_off.npy':847004048,'pc_smiles.npy':5520120190}

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            result.update(block)
    return result.hexdigest()

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')

def extract(mass,offsets,buffer,queries,out,max_unique=2000000):
    """Return ALL source rows in fixed observed windows. Pure query-only API."""
    out.mkdir(parents=True,exist_ok=True)
    selected=[]
    for query in queries:
        assert set(query)=={'molecule_id','neutral','precursor'}
        assert len(query['neutral'])==len(query['precursor'])>0
        pieces=[]
        for neutral,precursor in zip(query['neutral'],query['precursor']):
            assert np.isfinite(neutral) and np.isfinite(precursor) and precursor>0
            delta=precursor*20e-6
            left=int(np.searchsorted(mass,neutral-delta,side='left'))
            right=int(np.searchsorted(mass,neutral+delta,side='right'))
            if left:assert mass[left-1]<neutral-delta
            if right<len(mass):assert mass[right]>neutral+delta
            pieces.append(np.arange(left,right,dtype=np.int64))
        selected.append(np.unique(np.concatenate(pieces)))
    unique=np.unique(np.concatenate(selected))
    counts=np.asarray([len(x) for x in selected],dtype=np.int64)
    survey=dict(utc=utc(),queries=len(queries),unique_source_rows=len(unique),total_query_rows=int(counts.sum()),
        candidate_count=dict(min=int(counts.min()),median=float(np.median(counts)),max=int(counts.max())),
        ppm=20,answer_access=False,source_rows=len(mass),max_unique=max_unique)
    save(out/'EXTRACTION_SURVEY.json',survey)
    if len(unique)>max_unique:
        raise RuntimeError('Predeclared size stop; preserve survey and reassess before canonicalization')
    local_indices=np.concatenate([np.searchsorted(unique,x) for x in selected]).astype(np.int32)
    query_offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
    np.savez_compressed(out/'query_windows.npz',indices=local_indices,offsets=query_offsets,
        query_ids=np.asarray([q['molecule_id'] for q in queries],dtype=str),source_rows=unique,
        masses=np.asarray(mass[unique],dtype=np.float64))
    with gzip.open(out/'unique_structures.jsonl.gz','wt',encoding='utf8',newline='\n',compresslevel=6) as stream:
        for index,row in enumerate(unique):
            start,end=int(offsets[row]),int(offsets[row+1])
            assert 0<=start<end<=len(buffer)
            smiles=bytes(buffer[start:end]).decode('ascii')
            assert smiles and '\n' not in smiles
            stream.write(json.dumps(dict(index=index,source_row=int(row),mass=float(mass[row]),smiles=smiles),separators=(',',':'))+'\n')
    return survey

def main():
    start=time.monotonic();out=Path('/kaggle/working')
    # The user's 20 GiB reserve applies to the LOCAL PC, checked before launch
    # and download. Kaggle output has its own smaller filesystem quota; source
    # arrays are mounted read-only and are never copied into working storage.
    remote_free=int(shutil.disk_usage(out).free)
    save(out/'BOOT_PREFLIGHT.json',dict(utc=utc(),remote_free_bytes=remote_free,
        remote_required_bytes=2*1024**3,local_reserve_checked_by_launcher=True))
    assert remote_free>=2*1024**3,'Need 2 GiB output space for bounded extraction'
    queries=json.loads(QUERY_JSON);assert len(queries)==512
    save(out/'queries.json',queries)
    paths={}
    for name,size in SOURCE_EXPECTED_BYTES.items():
        matches=list(Path('/kaggle/input').rglob(name));assert len(matches)==1,(name,matches)
        path=matches[0];assert path.stat().st_size==size,(name,path.stat().st_size)
        paths[name]=path
    source_pins={name:dict(bytes=p.stat().st_size,sha256=sha(p)) for name,p in paths.items()}
    save(out/'SOURCE_FREEZE.json',dict(utc=utc(),dataset='ahmedberatozer/casmi26-pubchem-tier',files=source_pins,
        query_json_sha256=hashlib.sha256(QUERY_JSON.encode()).hexdigest(),numpy_version=np.__version__,cpu_threads=1))
    mass=np.load(paths['pc_mass.npy'],mmap_mode='r',allow_pickle=False)
    offsets=np.load(paths['pc_off.npy'],mmap_mode='r',allow_pickle=False)
    buffer=np.load(paths['pc_smiles.npy'],mmap_mode='r',allow_pickle=False)
    assert mass.ndim==offsets.ndim==buffer.ndim==1
    assert mass.dtype.kind=='f' and offsets.dtype.kind in 'iu' and buffer.dtype.itemsize==1
    assert len(mass)==105875489 and len(offsets)==len(mass)+1
    assert offsets[0]==0 and offsets[-1]==len(buffer)
    previous=-np.inf
    for i in range(0,len(mass),1000000):
        chunk=np.asarray(mass[i:i+1000000])
        assert np.isfinite(chunk).all() and chunk[0]>=previous and np.all(np.diff(chunk)>=0)
        previous=chunk[-1]
    survey=extract(mass,offsets,buffer,queries,out)
    outputs=['BOOT_PREFLIGHT.json','SOURCE_FREEZE.json','queries.json','EXTRACTION_SURVEY.json','query_windows.npz','unique_structures.jsonl.gz']
    report=dict(status='QUERY_ONLY_PUBCHEM_WINDOWS_FROZEN',utc=utc(),seconds=time.monotonic()-start,survey=survey,
        output_files={name:dict(bytes=(out/name).stat().st_size,sha256=sha(out/name)) for name in outputs},
        labels_or_formulae_read=False,gpu_used=False,new_submission=False)
    save(out/'EXTRACT_COMPLETE.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()

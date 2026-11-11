"""ANSWER-AWARE catalogue oracle. This output is NOT a prediction candidate pool."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import gzip,hashlib,json,shutil,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
TARGET_JSON = '__TARGET_JSON_PLACEHOLDER__'
EXPECTED_JSON = '__EXPECTED_JSON_PLACEHOLDER__'

def utc():return datetime.now(timezone.utc).isoformat()
def save(path,x):Path(path).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def matched_indices(index,targets,chunk_size=1000000):
    targets=np.asarray(sorted(set(targets)),dtype='S14')
    assert len(targets)>0
    for start in range(0,len(index),chunk_size):
        values=np.asarray(index[start:start+chunk_size])
        positions=np.searchsorted(targets,values)
        bounded=np.minimum(positions,len(targets)-1)
        hits=np.flatnonzero((positions<len(targets))&(targets[bounded]==values))
        if len(hits):yield start+hits

def main():
    started=time.monotonic();out=Path('/kaggle/working')
    assert shutil.disk_usage(out).free>=2*1024**3
    payload=json.loads(TARGET_JSON);expected=json.loads(EXPECTED_JSON)
    assert payload['answer_aware_diagnostic'] is True
    keys=payload['lookup_keys'];assert all(len(k)==14 and k.isupper() for k in keys)
    paths=list(Path('/kaggle/input').rglob('pc_ik14.npy'));assert len(paths)==1
    base=paths[0].parent
    files={'pc_ik14.npy':base/'pc_ik14.npy'}
    for name in ('pc_mass.npy','pc_off.npy','pc_smiles.npy'):files[name]=base/'casmi26-pubchem-tier'/name
    actual={}
    for name,path in files.items():
        assert path.stat().st_size==expected[name]['bytes'],name
        digest=sha(path);assert digest==expected[name]['sha256'],name
        actual[name]=dict(bytes=path.stat().st_size,sha256=digest)
    save(out/'SOURCE_FREEZE.json',dict(utc=utc(),files=actual,answer_aware_diagnostic=True,
        target_json_sha256=hashlib.sha256(TARGET_JSON.encode()).hexdigest(),numpy_version=np.__version__))
    key_index=np.load(files['pc_ik14.npy'],mmap_mode='r',allow_pickle=False)
    mass=np.load(files['pc_mass.npy'],mmap_mode='r',allow_pickle=False)
    off=np.load(files['pc_off.npy'],mmap_mode='r',allow_pickle=False)
    buf=np.load(files['pc_smiles.npy'],mmap_mode='r',allow_pickle=False)
    assert key_index.shape==mass.shape==(105875489,) and key_index.dtype==np.dtype('S14')
    assert len(off)==len(mass)+1 and off[0]==0 and off[-1]==len(buf)
    chunks=list(matched_indices(key_index,keys))
    hits=np.concatenate(chunks) if chunks else np.empty(0,dtype=np.int64)
    def record(row):
        row=int(row);a,b=int(off[row]),int(off[row+1]);assert 0<=a<b<=len(buf)
        return dict(source_row=row,index_key=bytes(key_index[row]).decode('ascii'),mass=float(mass[row]),smiles=bytes(buf[a:b]).decode('ascii'))
    with gzip.open(out/'ORACLE_MATCHES_NOT_PREDICTIONS.jsonl.gz','wt',encoding='utf8',newline='\n') as f:
        for row in hits:f.write(json.dumps(record(row),separators=(',',':'))+'\n')
    save(out/'alignment_controls.json',[record(i) for i in np.linspace(0,len(mass)-1,32,dtype=np.int64)])
    save(out/'DIAGNOSTIC_INPUT.json',payload)
    names=['SOURCE_FREEZE.json','ORACLE_MATCHES_NOT_PREDICTIONS.jsonl.gz','alignment_controls.json','DIAGNOSTIC_INPUT.json']
    report=dict(status='ANSWER_AWARE_LOOKUP_COMPLETE_NOT_PREDICTIONS',utc=utc(),seconds=time.monotonic()-started,
        source_rows=len(mass),lookup_keys=len(keys),matching_source_rows=len(hits),
        matched_lookup_keys=len(set(bytes(key_index[i]).decode('ascii') for i in hits)),
        files={n:dict(sha256=sha(out/n),bytes=(out/n).stat().st_size) for n in names},gpu_used=False,new_submission=False)
    save(out/'LOOKUP_COMPLETE.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()

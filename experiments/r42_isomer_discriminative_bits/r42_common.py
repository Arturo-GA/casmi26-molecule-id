import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,time,sys,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def ep(n):return ROOT/'experiments'/n
R32=ep('r32_representation_foundation');R34=ep('r34_structural_finetuning');R35=ep('r35_open_retrieval');R36=ep('r36_composition_reranking');R37=ep('r37_strong_base_transfer');R39=ep('r39_condition_dropout');R41=ep('r41_discriminative_fingerprint_audit')
CPU=ROOT/'.venv/Scripts/python.exe'
GPU=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
ARMS=('continue','random_bits','discriminative_bits')
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,p)
def state(stage,**kw):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R42',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),**kw);save(p,s)
def log(event,**kw):
    v=dict(event=event,utc=utc());v.update(kw);print(json.dumps(v,ensure_ascii=False),flush=True)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20;return free
def loadz(p):
    import numpy as np
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def boundaries(pairs,lengths):
    import numpy as np
    out=[0];n=blocks=0
    for i,p in enumerate(pairs):
        need=int(((lengths[p]+127)//128).sum())
        if n and (n==16 or blocks+need>128):out.append(i);n=blocks=0
        n+=1;blocks+=need
    out.append(len(pairs));return np.array(out,np.int64)

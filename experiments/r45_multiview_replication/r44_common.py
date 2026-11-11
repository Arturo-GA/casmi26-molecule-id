import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json,time,hashlib,sys,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation';R34=ROOT/'experiments/r34_structural_finetuning';R35=ROOT/'experiments/r35_open_retrieval';R36=ROOT/'experiments/r36_composition_reranking';R42=ROOT/'experiments/r42_isomer_discriminative_bits'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def state(stage,**kw):
    p=HERE/'state.json';v=read(p) if p.exists() else dict(experiment='R45',created_utc=utc());v.update(stage=stage,updated_utc=utc(),**kw);save(p,v)
def log(event,**kw):
    v=dict(event=event,utc=utc());v.update(kw);print(json.dumps(v,ensure_ascii=False),flush=True)
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

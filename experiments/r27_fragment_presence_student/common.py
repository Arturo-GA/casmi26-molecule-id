"""Local R27 helpers, CPU one thread; no other experiment execution."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['CUDA_CACHE_PATH']=str(ROOT/'runtime/cuda_cache')
os.environ['NUMBA_CACHE_DIR']=str(HERE/'cache/numba')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib,json,time
from datetime import datetime,timezone
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def h(v):return hashlib.sha256(('R27:'+str(v)).encode()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
H=1.00782503223
def seed(v):return int(hashlib.sha256(str(v).encode()).hexdigest()[:16],16)

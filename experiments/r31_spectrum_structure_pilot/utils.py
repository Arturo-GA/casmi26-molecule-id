import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R27=HERE.parent/'r27_fragment_presence_student'
R28=HERE.parent/'r28_isomer_contrastive'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
import json,hashlib,time
from datetime import datetime,timezone
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def sha(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def h(s):return hashlib.sha256(('R31:'+str(s)).encode()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()

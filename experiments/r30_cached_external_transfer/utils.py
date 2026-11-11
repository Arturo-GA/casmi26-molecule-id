import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R10=HERE.parent/'r10_r8_confirmation_0479_gpu';R27=HERE.parent/'r27_fragment_presence_student';R28=HERE.parent/'r28_isomer_contrastive';R29=HERE.parent/'r29_held_base_smoke'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
import json,hashlib,time
from datetime import datetime,timezone
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def seed(s):return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)

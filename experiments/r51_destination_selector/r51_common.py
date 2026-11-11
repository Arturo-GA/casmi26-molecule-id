import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R49=HERE.parent/'r49_tims_public_reliability';R50=HERE.parent/'r50_public_measurement_utility';sys.path.insert(0,str(R49))
from r49_common import read,save,sha,utc,loadz,disk,R10,R27,R32,R34,R35,R36,R46,R47,R48,GPU,CPU
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def state(stage,**kwargs):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R51',created_utc=utc());s.update(stage=stage,updated_utc=utc(),**kwargs);save(p,s)
def log(event,**kwargs):
    item=dict(event=event,utc=utc());item.update(kwargs);print(json.dumps(item),flush=True)

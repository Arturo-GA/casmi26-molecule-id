import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
import json,hashlib,time
from datetime import datetime,timezone
def utc(): return datetime.now(timezone.utc).isoformat()
def h(x): return hashlib.sha256(('R32-split-v1:'+str(x)).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
    return d.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def state(stage,**extra):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(started_utc=utc(),experiment='R32')
    if 'ERROR' not in stage and 'error' in s:
        s.setdefault('previous_errors',[]).append(dict(error=s.pop('error'),traceback=s.pop('traceback',None),utc=s.get('updated_utc')))
    s.update(stage=stage,updated_utc=utc(),**extra);save(p,s)
def check_disk():
    import shutil
    free=shutil.disk_usage(ROOT).free
    assert free>=20*1024**3, 'Preserve at least20GiB free disk'
    return free/1024**3

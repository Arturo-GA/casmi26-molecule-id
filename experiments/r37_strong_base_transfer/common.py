import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,time,sys,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
R32=ROOT/'experiments/r32_representation_foundation'
R34=ROOT/'experiments/r34_structural_finetuning'
R36=ROOT/'experiments/r36_composition_reranking'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
TORCH_PYTHON=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
CPU_PYTHON=ROOT/'.venv/Scripts/python.exe'
ARMS=('fp','fp_mass16','fp_isomer','mass','acquisition','scratch')
ALPHAS=(0.,.05,.10,.20,.35,.50)
SIMPLE=('base','mass','acquisition','scratch','fp_isomer','fp','fp_mass16')
METRICS=('mrr25','top1','top3','recall25','recall_pool')

def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def state(stage,**kw):
    path=HERE/'state.json';value=read(path) if path.exists() else dict(experiment='R37',created_utc=utc())
    value.update(stage=stage,updated_utc=utc(),**kw);save(path,value)
def log(event,**kw):
    value=dict(utc=utc(),event=event);value.update(kw)
    print(json.dumps(value,ensure_ascii=False),flush=True)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20;return free
def load_npz(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

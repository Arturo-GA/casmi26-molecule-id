import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,time,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def e(name):return ROOT/'experiments'/name
R32=e('r32_representation_foundation');R34=e('r34_structural_finetuning');R35=e('r35_open_retrieval');R36=e('r36_composition_reranking');R42=e('r42_isomer_discriminative_bits');R46=e('r46_learned_multiview')
CPU=ROOT/'.venv/Scripts/python.exe';GPU=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def loadz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def state(stage,**kw):
    p=HERE/'state.json';v=read(p) if p.exists() else dict(experiment='R47',created_utc=utc());v.update(stage=stage,updated_utc=utc(),**kw);save(p,v)
def log(event,**kw):
    payload=dict(event=event,utc=utc());payload.update(kw);print(json.dumps(payload),flush=True)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20;return free

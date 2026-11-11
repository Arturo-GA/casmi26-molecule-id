import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,time,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation';R34=ROOT/'experiments/r34_structural_finetuning'
R35=ROOT/'experiments/r35_open_retrieval';R36=ROOT/'experiments/r36_composition_reranking'
R37=ROOT/'experiments/r37_strong_base_transfer';R38=ROOT/'experiments/r38_metadata_robustness'
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
CPU_PYTHON=ROOT/'.venv/Scripts/python.exe'
TORCH_PYTHON=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
ARMS=('clean_continue','condition_dropout');MODES=('original','hide_ce','hide_instrument','hide_both')
METRICS=('mrr25','top1','top3','recall25')
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,p)
def state(stage,**kw):
    p=HERE/'state.json';s=read(p) if p.exists() else dict(experiment='R39',created_utc=utc())
    s.update(stage=stage,updated_utc=utc(),**kw);save(p,s)
def log(event,**kw):
    v=dict(utc=utc(),event=event);v.update(kw);print(json.dumps(v,ensure_ascii=False),flush=True)
def disk():
    v=shutil.disk_usage(ROOT).free/1024**3;assert v>=20;return v
def load_npz(p):
    import numpy as np
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def boundaries(pairs,lengths):
    import numpy as np
    out=[0];n=blocks=0
    for i,pair in enumerate(pairs):
        need=int(((lengths[pair]+127)//128).sum())
        if n and (n==16 or blocks+need>128):out.append(i);n=blocks=0
        n+=1;blocks+=need
    out.append(len(pairs));return np.asarray(out,np.int64)

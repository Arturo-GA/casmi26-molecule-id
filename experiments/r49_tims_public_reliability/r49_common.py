import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,time,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def e(n):return ROOT/'experiments'/n
R10=e('r10_r8_confirmation_0479_gpu');R27=e('r27_fragment_presence_student');R32=e('r32_representation_foundation');R34=e('r34_structural_finetuning');R35=e('r35_open_retrieval');R36=e('r36_composition_reranking');R46=e('r46_learned_multiview');R47=e('r47_multiview_outer');R48=e('r48_public_base_transfer')
GPU=Path(r'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe')
CPU=ROOT/'.venv/Scripts/python.exe'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    # Windows readers can briefly deny replacing an open destination. Retry only
    # this atomic filesystem operation, never the calculation/experiment.
    for attempt in range(40):
        try:os.replace(t,p);break
        except PermissionError:
            if attempt==39:raise
            time.sleep(min(.05*(attempt+1),.2))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def state(stage,**kw):
    p=HERE/'state.json';v=read(p) if p.exists() else dict(experiment='R49',created_utc=utc());v.update(stage=stage,updated_utc=utc(),**kw);save(p,v)
def log(event,**kw):
    v=dict(event=event,utc=utc());v.update(kw);print(json.dumps(v),flush=True)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20;return free

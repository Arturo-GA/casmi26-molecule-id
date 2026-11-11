import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,hashlib,time,shutil
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R32=HERE.parent/'r32_representation_foundation';R34=HERE.parent/'r34_structural_finetuning';R35=HERE.parent/'r35_open_retrieval'
CPU=ROOT/'.venv/Scripts/python.exe'
GPU=Path(json.loads((HERE.parent/'r59b_identity_corrected_integration/PROCESS_RECEIPT.json').read_text())['gpu_interpreter'])
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def state(stage,**kw):save(HERE/'state.json',dict(experiment='R63',utc=utc(),stage=stage,**kw))
def disk():
 free=shutil.disk_usage(ROOT).free/1024**3;assert free>=20,'Preserve20GiB';return free
def log(event,**kw):
 payload={'utc':utc(),'event':event};payload.update(kw);print(json.dumps(payload),flush=True)

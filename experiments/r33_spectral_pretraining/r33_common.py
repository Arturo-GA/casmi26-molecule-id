import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R32=ROOT/'experiments/r32_representation_foundation'
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
import sys,json,hashlib,time,shutil
from datetime import datetime,timezone
sys.path.insert(0,str(R32))

def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(temp,path)
def state(stage,**fields):
    path=HERE/'state.json';old=read(path) if path.exists() else dict(experiment='R33',created_utc=utc())
    old.update(stage=stage,updated_utc=utc(),**fields);save(path,old)
def disk():
    free=shutil.disk_usage(ROOT).free/1024**3
    assert free>=20,'Preserve at least20GiB free';return free
def torch_settings(torch):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)


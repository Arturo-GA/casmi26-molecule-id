"""Portable NPZ numeric test in existing GPU environment; no packages changed."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np,torch
t=time.monotonic();disk();assert torch.cuda.is_available()
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
q=loadz(HERE/'upload/query_logits.npz');fixture=loadz(HERE/'upload/r57_fixture.npz')
positions=np.flatnonzero(fixture['fp_bits']<4096);own=fixture['fp_bits'][positions]
x=np.unpackbits(fixture['packed'],axis=1,count=len(fixture['fp_bits']),bitorder='big')[:,positions]
x=np.tile(x,(13,1))[:8192].astype(np.float64)
w=np.column_stack([q['pretrained'][0,own],q['prior'][own],q['acquisition'][0,own],q['pretrained'][q['permutation'][0],own],q['scratch'][0,own]]).astype(np.float64)
cpu=x@w
with torch.inference_mode():gpu=(torch.from_numpy(x).cuda()@torch.from_numpy(w).cuda()).cpu().numpy()
err=float(np.max(abs(cpu-gpu)));assert err<=1e-7,err
report=dict(status='PASS',utc=utc(),seconds=time.monotonic()-t,shape=list(x.shape),score_columns=5,max_abs_error=err,
    gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,peak_gpu_gib=float(torch.cuda.max_memory_allocated()/1024**3),
    gpu_cap_gib=6,cpu_threads=1,query_manifest_sha256=sha(HERE/'upload/R58_INPUT_MANIFEST.json'),training_performed=False)
save(HERE/'GPU_PREFLIGHT.json',report);print(__import__('json').dumps(report,indent=2),flush=True)

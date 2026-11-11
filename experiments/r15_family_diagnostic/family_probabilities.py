"""Frozen family-head diagnostic inference from cached R13 embeddings; CPU only."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import ctypes,json,sys,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;R13=HERE.parent/'r13_molecular_families_local_gpu';PAYLOAD=HERE.parent/'r14_public_base_families/upload'
sys.path.insert(0,str(PAYLOAD));import score
def main():
    start=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
    with np.load(R13/'results/ranking_layout.npz') as z:lookup={int(q):i for i,q in enumerate(z['qids'])}
    with np.load(R13/'results/evaluation_8601.npz') as z:qids=z['qids']
    ix=[lookup[int(q)] for q in qids];pred=[]
    for seed in (8601,8602,8603):
        x=torch.tensor(np.load(R13/f'cache/held_{seed}.npy')[ix])
        with torch.inference_mode():p=score.probabilities(score.load_head(PAYLOAD,'families',seed,'cpu'),x).numpy()
        pred.append(p)
    values=np.stack(pred);assert np.isfinite(values).all() and values.min()>=0 and values.max()<=1
    np.savez_compressed(HERE/'family_probabilities.npz',probabilities=values,qids=qids)
    report=dict(status='PASS',queries=len(ix),seeds=3,labels=values.shape[-1],cpu_threads=1,gpu=False,
                training=False,seconds=time.monotonic()-start,classification_threshold=.5,
                probabilities_not_calibrated_for_structure_correctness=True)
    (HERE/'family_inference_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()

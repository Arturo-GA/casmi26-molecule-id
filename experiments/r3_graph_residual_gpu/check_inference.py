"""CPU-only end-to-end inference check on two TRAIN queries, never held-out tuning."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import json
from pathlib import Path
import torch
import kernel as k
HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)
data=k.Data(HERE/'upload',torch.device('cpu'));indices=data.splits['train'][:2]
results={}
for arm in k.ARMS:
    model=k.Model(arm)
    model.load_state_dict(torch.load(HERE/'preflight'/f'preflight_{arm}.pt',map_location='cpu',weights_only=True))
    ranks,scores,neural=k.predict(model,data,indices)
    assert k.np.isfinite(scores).all() and k.np.isfinite(neural).all()
    assert ((ranks>=1)&(ranks<=data.counts[indices])).all()
    results[arm]=dict(ranks=ranks.tolist(),scores=len(scores),status='PASS')
(HERE/'preflight/inference.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results))

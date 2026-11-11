"""Check preserved R3 checkpoints in FP32 on TRAIN data, CPU one thread only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import kernel as k
HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)
data=k.Data(HERE/'upload',torch.device('cpu'))
report={}
for arm in ('fingerprint','graph'):
    checkpoint=torch.load(HERE/'remote_output'/f'model_{arm}_8301.pt',map_location='cpu',weights_only=True)
    model=k.Model(arm);model.load_state_dict(checkpoint['state_dict']);model.train()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    b=data.training_batch(data.splits['train'][:8],arm);score,aux=model(b)
    loss=F.cross_entropy(score,torch.zeros(8,dtype=torch.long))+.1*F.binary_cross_entropy_with_logits(aux,b['target_fp'],pos_weight=data.pos_weight)
    assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    report[arm]=dict(status='PASS',checkpoint_epoch=checkpoint['best_epoch'],fp32_train_loss=float(loss.detach()),
        checkpoint_weights_finite=True,fp32_sample_gradient_finite=True)
report['scope']='Saved checkpoints on eight TRAIN queries only; does not reproduce the exact failing AMP batch or establish its root cause.'
(HERE/'checkpoint_health.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))

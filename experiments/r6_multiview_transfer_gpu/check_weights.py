"""Inspect saved best checkpoints on CPU only. Never retrain or change selection."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import importlib.util
import json
from pathlib import Path
import torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('r6_frozen', HERE / 'kernel.py')
kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)
metrics = json.loads((HERE / 'remote_output/metrics.json').read_text())
records = []
for selection in metrics['selection']:
    name = f"model_{selection['arm']}_{selection['seed']}.pt"
    path = HERE / 'remote_output' / name
    ck = torch.load(path, weights_only=True, map_location='cpu')
    assert ck['kernel_sha256'] == metrics['kernel_sha256']
    assert all(ck[k] == selection[k] for k in ('arm', 'seed', 'best_epoch'))
    assert all(torch.isfinite(t).all() for t in ck['state_dict'].values())
    model = kernel.Model(selection['arm'])
    model.load_state_dict(ck['state_dict'], strict=True)
    n = sum(p.numel() for p in model.parameters())
    assert n == 15855494
    records.append(dict(filename=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        parameters=n, best_epoch=ck['best_epoch'], finite=True, strict_state_load=True))
    del model, ck
report = dict(status='PASS', device='CPU', threads=1, models=records,
              scope='Finite tensors, exact architecture and validation-selected epoch; no new inference or training')
(HERE / 'checkpoint_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(dict(status='PASS', checkpoints=len(records), device='CPU', threads=1)))

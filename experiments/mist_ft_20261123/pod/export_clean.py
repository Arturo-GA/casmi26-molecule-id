"""MIST-FT, pod side: re-save a checkpoint with plain types only (loadable with torch.load(weights_only=True)).

  python export_clean.py runs/M/best.ckpt out/mist_ft_M.pt
Keeps the architecture (config.model), the EMA weights as float16-free float32 tensors and, when present, the
count-matched threshold measured on the timsTOF validation fold.
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location='cpu', weights_only=False)
model_cfg = {k: (v if isinstance(v, (bool, int, float, str)) or v is None else str(v)) for k, v in dict(ck['config']['model']).items()}
out = {'config': {'model': model_cfg, 'data': {'dataset_name': str(ck['config'].get('data', {}).get('dataset_name'))}},
       'ema_model': {k: v.detach().clone() for k, v in ck['ema_model'].items()}}
ft = ck.get('ft')
if ft:
    out['threshold'] = float(ft['threshold'])
    out['step'] = int(ck.get('step', 0))
torch.save(out, dst)
chk = torch.load(dst, map_location='cpu', weights_only=True)
print('clean checkpoint', dst, '| tensors', len(chk['ema_model']), '| parameters', sum(v.numel() for v in chk['ema_model'].values()), '| model config', chk['config']['model'],
      '| threshold', chk.get('threshold'))

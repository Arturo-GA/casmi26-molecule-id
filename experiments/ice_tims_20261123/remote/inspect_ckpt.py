"""Print what the public checkpoints record about their own training (hyper-parameters, epochs), to learn the
fine-tuning recipe. Read-only."""
import pathlib
import torch

torch.serialization.add_safe_globals([pathlib.PosixPath])
base = pathlib.Path('/workspace/ice/ice_tree/sota/ice_ckpt')
for name in ('msg_all/gen', 'tims_ft3', 'tims_ft2'):
    p = base / name / 'best.ckpt'
    try:
        ck = torch.load(p, map_location='cpu', weights_only=False)
    except Exception as e:
        print(name, 'load failed:', repr(e)[:200]); continue
    hp = ck.get('hyper_parameters', {})
    n = sum(v.numel() for v in ck['state_dict'].values())
    print(f'=== {name}: keys {sorted(ck.keys())} | epoch {ck.get("epoch")} | global_step {ck.get("global_step")} | parameters {n:,} | lightning {ck.get("pytorch-lightning_version")}')
    for k in sorted(hp):
        print(f'   {k} = {str(hp[k])[:160]}')
    cb = ck.get('callbacks', {})
    for k, v in cb.items():
        print('   callback', str(k)[:80], {a: str(b)[:120] for a, b in v.items() if a in ('best_model_score', 'best_model_path', 'monitor', 'wait_count', 'stopped_epoch', 'patience')})

"""MIST-FT, pod side: weight-space interpolation between the public checkpoint (Z) and a fine-tuned one.

  python interp_eval.py --ft runs/M/best.ckpt --tag M --alphas 0 0.25 0.5 0.75 1 [--save 0.5 0.75]
theta(alpha) = (1 - alpha) * Z + alpha * FT. Fine-tuning from the same start keeps both in one basin, so the mix
usually keeps most of the gain on the new data while forgetting less of the old (here: timsTOF hold-out against the
MassSpecGym validation and test folds). Prints spectrum-level Tanimoto (bits with p >= 0.187) and the loss per fold;
--save writes the mixes as clean checkpoints out/mist_ft_<tag><alpha*100>.pt.
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, '/workspace/mist')
sys.path.insert(0, '/workspace/frigid/FRIGID/src')
import train_mist as TM  # noqa: E402
from mist.models.checkpoint import load_mist_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ft', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--init', default='ckpt/mist_msg_aug.ckpt')
    ap.add_argument('--feat', default='feat')
    ap.add_argument('--msg', default='ref/x_msg_compact/data/compact/msg')
    ap.add_argument('--alphas', type=float, nargs='+', default=[0, 0.25, 0.5, 0.75, 1])
    ap.add_argument('--save', type=float, nargs='*', default=[])
    a = ap.parse_args()
    data = TM.Data(a.feat, a.msg, 0)
    z = torch.load(a.init, map_location='cpu', weights_only=False)
    f = torch.load(a.ft, map_location='cpu', weights_only=False)
    fold_mode = f.get('ft', {}).get('fold_mode', 'mod')
    model = load_mist_checkpoint(a.init, device='cuda')
    cfg = {k: (v if isinstance(v, (bool, int, float, str)) or v is None else str(v)) for k, v in dict(z['config']['model']).items()}
    rows = []
    for al in a.alphas:
        sd = {k: ((1 - al) * z['ema_model'][k].float() + al * f['ema_model'][k].float()).to(z['ema_model'][k].dtype) if z['ema_model'][k].is_floating_point() else f['ema_model'][k]
              for k in z['ema_model']}
        model.load_state_dict(sd, strict=True)
        r = dict(alpha=al)
        for name, idx in (('tims_val', data.tims['val']), ('tims_test', data.tims['test']), ('msg_val', data.msg['val']), ('msg_test', data.msg['test'])):
            r[name] = TM.evaluate(model, data, idx, fold_mode)
        rows.append(r)
        print(f"alpha {al:.2f} | " + ' | '.join(f"{k} tani {v['tani']:.4f} loss {v['loss']:.4f}" for k, v in r.items() if isinstance(v, dict)), flush=True)
        if any(abs(al - s) < 1e-9 for s in a.save):
            out = f'out/mist_ft_{a.tag}{int(round(al * 100)):03d}.pt'
            torch.save({'config': {'model': cfg, 'data': {'dataset_name': 'msg_all'}}, 'ema_model': {k: v.cpu().clone() for k, v in sd.items()},
                        'threshold': float(r['tims_val']['thr_count_matched']), 'alpha': float(al)}, out)
            print('saved', out, flush=True)
    json.dump(rows, open(f'out/interp_{a.tag}.json', 'w'), indent=1)
    print('INTERP_DONE')


if __name__ == '__main__':
    main()

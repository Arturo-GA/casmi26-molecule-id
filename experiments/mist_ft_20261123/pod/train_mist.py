"""MIST-FT, pod side: fine-tune the public MIST encoder on timsTOF tokens, optionally mixed with MassSpecGym rows.

  python train_mist.py --feat feat --msg ref/x_msg_compact/data/compact/msg --init ckpt/mist_msg_aug.ckpt --out runs/M \
      --mix-msg 1 --epochs 8 --lr 1e-4 --batch 256 --seed 0
All data live on the GPU (tokens are tiny). Loss of the repository: cosine + 0.1 soft Tanimoto on the 4096 bits and
0.4 cosine on the intermediate stages against the folded target (the folding convention is the one under which the
public checkpoint scores best, measured before training). Evaluation with the EMA weights; checkpoints are written in
the public format (config + ema_model), so the repository's loader reads them.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/workspace/frigid/FRIGID/src')
from mist.models.checkpoint import load_mist_checkpoint  # noqa: E402

DEV = 'cuda'


def unpack(fp):
    """[B,512] uint8 (little-endian packed) -> [B,4096] float."""
    sh = torch.arange(8, device=fp.device, dtype=torch.uint8)
    return ((fp[:, :, None] >> sh) & 1).reshape(fp.shape[0], 4096).float()


def fold(t, d, mode):
    k = t.shape[1] // d
    if k == 1:
        return t
    return t.view(t.shape[0], k, d).amax(1) if mode == 'mod' else t.view(t.shape[0], d, k).amax(2)


def fp_loss(stages, t, fold_mode):
    p = stages[-1].float()
    cos = 1 - F.cosine_similarity(p, t, dim=1)
    inter = (p * t).sum(1)
    tan = 1 - inter / (p.sum(1) + t.sum(1) - inter + 1e-8)
    mid = torch.stack([1 - F.cosine_similarity(q.float(), fold(t, q.shape[1], fold_mode), dim=1) for q in stages[:-1]]).mean(0)
    return cos + 0.1 * tan + 0.4 * mid, cos, tan, mid


def augment(fv, it, ln, p_drop, p_scale):
    """Repository augmentation on tokens: drop fragments (CLS stays), rescale some intensities, renormalise, repack."""
    B, L = it.shape
    pos = torch.arange(L, device=it.device)[None]
    is_cls = pos == (ln - 1)[:, None]
    is_frag = pos < (ln - 1)[:, None]
    keep = is_frag & (torch.rand(B, L, device=it.device) >= p_drop)
    scale = torch.where(torch.rand(B, L, device=it.device) < p_scale, torch.randn(B, L, device=it.device) + 1.0, torch.ones(B, L, device=it.device)).clamp_min(0)
    x = it * scale * keep
    x = x / (x.amax(1, keepdim=True) + 1e-12)
    x = torch.where(is_cls, torch.ones_like(x), x)
    valid = keep | is_cls
    order = ((~valid).long() * L + pos).argsort(1)
    fv = fv.gather(1, order[:, :, None].expand(-1, -1, fv.shape[2]))
    x = x.gather(1, order)
    n = valid.sum(1)
    live = pos < n[:, None]
    return fv * live[:, :, None], x * live, n


class Data:
    def __init__(self, feat, msg_dir, mix_msg):
        f = Path(feat)
        fold_ = np.load(f / 'fold.npy')
        mol = np.load(f / 'mol.npy')
        fps = np.load(f / 'fps.npy')
        parts = [dict(fv=np.load(f / 'form_vec.npy'), it=np.load(f / 'intens.npy'), ion=np.load(f / 'ion.npy'), ln=np.load(f / 'length.npy'), fp=fps[mol])]
        n_t = len(fold_)
        self.tims = {k: torch.from_numpy(np.flatnonzero(fold_ == v)).to(DEV) for k, v in (('train', 0), ('val', 1), ('test', 2))}
        self.msg = {}
        off = n_t
        for split in ('train', 'val', 'test'):
            c = Path(msg_dir) / split / 'part_00000'
            ln = np.load(c / 'lengths.npy')
            parts.append(dict(fv=np.load(c / 'form_vec.npy'), it=np.load(c / 'intens.npy'), ion=np.load(c / 'ion_vec.npy')[:, 0], ln=ln, fp=np.load(c / 'fingerprints.npy')))
            self.msg[split] = torch.arange(off, off + len(ln), device=DEV)
            off += len(ln)
        self.FV = torch.from_numpy(np.concatenate([p['fv'] for p in parts]).astype(np.int16)).to(DEV)
        self.IT = torch.from_numpy(np.concatenate([p['it'] for p in parts]).astype(np.float16)).to(DEV)
        self.ION = torch.from_numpy(np.concatenate([p['ion'] for p in parts]).astype(np.uint8)).to(DEV)
        self.LN = torch.from_numpy(np.concatenate([p['ln'] for p in parts]).astype(np.int64)).to(DEV)
        self.FP = torch.from_numpy(np.concatenate([p['fp'] for p in parts]).astype(np.uint8)).to(DEV)
        chk = np.unpackbits(parts[0]['fp'][:8], axis=1, bitorder='little').astype(np.float32)
        assert np.array_equal(unpack(self.FP[:8]).cpu().numpy(), chk)
        self.train = torch.cat([self.tims['train'], self.msg['train']]) if mix_msg else self.tims['train']
        print('rows: timsTOF', {k: int(len(v)) for k, v in self.tims.items()}, '| MassSpecGym', {k: int(len(v)) for k, v in self.msg.items()}, '| training rows', int(len(self.train)), flush=True)

    def batch(self, idx, aug=None):
        fv, it, ln = self.FV[idx].float(), self.IT[idx].float(), self.LN[idx]
        if aug is not None:
            m = torch.rand(len(idx), device=DEV) < aug[0]
            fa, ia, la = augment(fv, it, ln, aug[1], aug[2])
            fv, it, ln = torch.where(m[:, None, None], fa, fv), torch.where(m[:, None], ia, it), torch.where(m, la, ln)
        L = it.shape[1]
        pos = torch.arange(L, device=DEV)[None]
        live = pos < ln[:, None]
        return dict(form_vec=fv, intens=it, types=(pos == (ln - 1)[:, None]).long() * 3, ion_vec=self.ION[idx].float()[:, None] * live, num_peaks=ln,
                    instruments=torch.zeros(len(idx), device=DEV)), unpack(self.FP[idx])


@torch.no_grad()
def evaluate(model, data, idx, fold_mode, thr=0.187, cap=30000):
    model.eval()
    if len(idx) > cap:
        idx = idx[torch.linspace(0, len(idx) - 1, cap, device=DEV).long()]
    tot = dict(loss=0.0, cos=0.0, tani=0.0, bits=0.0, true=0.0)
    ps = []
    for b in range(0, len(idx), 2048):
        bt, t = data.batch(idx[b:b + 2048])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out, aux = model(bt)
        loss, cos, _, _ = fp_loss([*aux['int_preds'], out], t, fold_mode)
        p = out.float()
        on = p >= thr
        tb = t > 0.5
        tani = (on & tb).sum(1) / (on | tb).sum(1).clamp_min(1)
        n = len(t)
        tot['loss'] += float(loss.sum()); tot['cos'] += float((1 - cos).sum()); tot['tani'] += float(tani.sum()); tot['bits'] += float(on.sum()); tot['true'] += float(tb.sum())
        ps.append(p.flatten()[::97].cpu())
    n = len(idx)
    res = {k: v / n for k, v in tot.items()}
    q = torch.cat(ps).numpy()
    res['thr_count_matched'] = float(np.quantile(q, 1 - res['true'] / 4096))          # threshold whose on-bit count equals the reference count
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--msg', required=True)
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mix-msg', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--total-steps', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--aug', type=float, nargs=3, default=[0.5, 0.1, 0.1], help='share of samples augmented, peak drop probability, intensity rescale probability')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(a.feat, a.msg, a.mix_msg)
    raw = torch.load(a.init, map_location='cpu', weights_only=False)
    model = load_mist_checkpoint(a.init, device=DEV)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    # folding convention of the intermediate targets: the one the public checkpoint agrees with
    model.eval()
    with torch.no_grad():
        bt, t = data.batch(data.msg['val'][:4096])
        o, aux = model(bt)
        agree = {m: float(np.mean([F.cosine_similarity(q.float(), fold(t, q.shape[1], m), dim=1).mean().item() for q in aux['int_preds']])) for m in ('mod', 'blk')}
    fold_mode = max(agree, key=agree.get)
    print('intermediate stages', [int(q.shape[1]) for q in aux['int_preds']], '| agreement by folding convention', agree, '-> using', fold_mode, flush=True)
    spe = math.ceil(len(data.train) / a.batch)
    total = a.total_steps or a.epochs * spe
    every = a.eval_every or spe
    if a.smoke:
        total, every = 60, 30
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    lr_at = lambda s: a.lr * (s + 1) / a.warmup if s < a.warmup else 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(total - a.warmup, 1)))
    log = open(out / 'log.jsonl', 'a')

    def report(step, t0):
        r = dict(step=step, seconds=round(time.time() - t0))
        for name, idx in (('tims_val', data.tims['val']), ('tims_test', data.tims['test']), ('msg_val', data.msg['val']), ('msg_test', data.msg['test'])):
            r[name] = evaluate(ema, data, idx, fold_mode)
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + '\n')
        log.flush()
        return r

    t0 = time.time()
    best = (float('inf'), -1)
    r = report(0, t0)
    hist = [r]
    perm, run = None, dict(loss=0.0, n=0)
    for step in range(total):
        k = step % spe
        if k == 0:
            perm = data.train[torch.randperm(len(data.train), device=DEV)]
        idx = perm[k * a.batch:(k + 1) * a.batch]
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        model.train()
        bt, t = data.batch(idx, aug=a.aug)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o, aux = model(bt)
        loss = fp_loss([*aux['int_preds'], o], t, fold_mode)[0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        run['loss'] += float(loss)
        run['n'] += 1
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}/{total} | train loss {run['loss'] / run['n']:.4f} | lr {lr_at(step):.2e} | {(step + 1) / (time.time() - t0):.1f} it/s", flush=True)
            run = dict(loss=0.0, n=0)
        if (step + 1) % every == 0 or step + 1 == total:
            r = report(step + 1, t0)
            hist.append(r)
            ck = dict(checkpoint_kind='mist_ema_release', step=step + 1, config=raw['config'], ema_model=ema.state_dict(),
                      ft=dict(args=vars(a), fold_mode=fold_mode, metrics=r, threshold=r['tims_val']['thr_count_matched']))
            torch.save(ck, out / 'last.ckpt')
            if r['tims_val']['loss'] < best[0]:
                best = (r['tims_val']['loss'], step + 1)
                torch.save(ck, out / 'best.ckpt')
    (out / 'summary.json').write_text(json.dumps(dict(args=vars(a), fold_mode=fold_mode, agreement=agree, best_val_loss=best[0], best_step=best[1], history=hist), indent=1))
    print('TRAIN_DONE', round(time.time() - t0), 's | best step', best[1])


if __name__ == '__main__':
    main()

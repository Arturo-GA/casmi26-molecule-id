"""B0, pod side: fine-tune the public MIST encoder on timsTOF tokens mixed with MassSpecGym rows and, in the MS arms,
ICEBERG-simulated spectra (a fixed share of every batch).

  python train.py --feat feat_real --msg ref/x_msg_compact/data/compact/msg --init ckpt/mist_msg_aug.ckpt --out runs/M --seed 0
  python train.py ... --sim-feat feat_sim --sim-libs sim_ms --sim-share 0.25 --out runs/MS --seed 0

Copy of experiments/mist_ft_20261123/pod/train_mist.py (arm M recipe: public EMA weights as start, all weights free,
AdamW lr 1e-4, 500 warm-up steps, cosine, batch 256, EMA 0.999, bf16, repository loss and augmentation, MassSpecGym
mixed in) with three changes, identical for every arm:
  1. optional simulated rows: in the MS arms every batch holds round(batch * share) simulated rows and the rest real
     rows (timsTOF and MassSpecGym shuffled together);
  2. the number of steps is fixed by the REAL data in every arm: epochs * ceil((timsTOF train + MassSpecGym train) / batch);
     the evaluation interval is one such epoch;
  3. speed only: EMA with grouped (foreach) operations, same arithmetic; training loss accumulated on the GPU.
End point: best timsTOF validation loss (real spectra only). Checkpoints in the public format (config + ema_model).
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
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


def load_feat(f):
    f = Path(f)
    mol = np.load(f / 'mol.npy')
    return dict(fv=np.load(f / 'form_vec.npy'), it=np.load(f / 'intens.npy'), ion=np.load(f / 'ion.npy'), ln=np.load(f / 'length.npy'),
                fp=np.load(f / 'fps.npy')[mol], fold=np.load(f / 'fold.npy'), mol=mol, mols=pd.read_parquet(f / 'mols.parquet'))


class Data:
    def __init__(self, feat, msg_dir, sim_feat=None, sim_libs=()):
        r = load_feat(feat)
        parts = [r]
        n_t = len(r['fold'])
        self.tims = {k: torch.from_numpy(np.flatnonzero(r['fold'] == v)).to(DEV) for k, v in (('train', 0), ('val', 1), ('test', 2))}
        self.msg = {}
        off = n_t
        for split in ('train', 'val', 'test'):
            c = Path(msg_dir) / split / 'part_00000'
            ln = np.load(c / 'lengths.npy')
            parts.append(dict(fv=np.load(c / 'form_vec.npy'), it=np.load(c / 'intens.npy'), ion=np.load(c / 'ion_vec.npy')[:, 0], ln=ln, fp=np.load(c / 'fingerprints.npy')))
            self.msg[split] = torch.arange(off, off + len(ln), device=DEV)
            off += len(ln)
        self.sim = torch.zeros(0, dtype=torch.long, device=DEV)
        self.sim_info = {}
        if sim_feat:
            s = load_feat(sim_feat)
            lib_of_row = s['mols'].lib.to_numpy()[s['mol']]
            sel = np.flatnonzero(np.isin(lib_of_row, list(sim_libs)))
            parts.append({k: s[k][sel] for k in ('fv', 'it', 'ion', 'ln', 'fp')})
            self.sim = torch.arange(off, off + len(sel), device=DEV)
            off += len(sel)
            self.sim_info = dict(rows=int(len(sel)), molecules=int(len(np.unique(s['mol'][sel]))), libs=sorted(sim_libs),
                                 rows_by_lib={str(k): int(v) for k, v in pd.Series(lib_of_row).value_counts().items()})
        self.FV = torch.from_numpy(np.concatenate([p['fv'] for p in parts]).astype(np.int16)).to(DEV)
        self.IT = torch.from_numpy(np.concatenate([p['it'] for p in parts]).astype(np.float16)).to(DEV)
        self.ION = torch.from_numpy(np.concatenate([p['ion'] for p in parts]).astype(np.uint8)).to(DEV)
        self.LN = torch.from_numpy(np.concatenate([p['ln'] for p in parts]).astype(np.int64)).to(DEV)
        self.FP = torch.from_numpy(np.concatenate([p['fp'] for p in parts]).astype(np.uint8)).to(DEV)
        chk = np.unpackbits(parts[0]['fp'][:8], axis=1, bitorder='little').astype(np.float32)
        assert np.array_equal(unpack(self.FP[:8]).cpu().numpy(), chk)
        self.real = torch.cat([self.tims['train'], self.msg['train']])
        print('rows: timsTOF', {k: int(len(v)) for k, v in self.tims.items()}, '| MassSpecGym', {k: int(len(v)) for k, v in self.msg.items()},
              '| real training rows', int(len(self.real)), '| simulated', self.sim_info or 0, flush=True)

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


class Stream:
    """Endless shuffled stream over an index tensor, consumed in fixed-size chunks."""
    def __init__(self, idx, size):
        self.idx, self.size, self.k, self.perm, self.epochs = idx, size, 0, None, 0

    def next(self):
        if self.perm is None or (self.k + 1) * self.size > len(self.perm):
            self.perm = self.idx[torch.randperm(len(self.idx), device=DEV)]
            self.k = 0
            self.epochs += 1
        out = self.perm[self.k * self.size:(self.k + 1) * self.size]
        self.k += 1
        return out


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
    ap.add_argument('--sim-feat', default=None)
    ap.add_argument('--sim-libs', default='sim_ms')
    ap.add_argument('--sim-share', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=8)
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
    libs = tuple(x for x in a.sim_libs.split(',') if x)
    data = Data(a.feat, a.msg, a.sim_feat if a.sim_share > 0 else None, libs)
    n_sim = int(round(a.batch * a.sim_share)) if a.sim_share > 0 else 0
    n_real = a.batch - n_sim
    assert n_sim == 0 or len(data.sim) > 0, 'simulated share requested but no simulated rows'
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
    spe = math.ceil(len(data.real) / a.batch)                  # one epoch of the REAL data at the full batch size
    total, every = a.epochs * spe, spe
    if a.smoke:
        total, every = 60, 30
    print(f'steps {total} (every {every}) | batch {a.batch} = {n_real} real + {n_sim} simulated | seed {a.seed}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    lr_at = lambda s: a.lr * (s + 1) / a.warmup if s < a.warmup else 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(total - a.warmup, 1)))
    log = open(out / 'log.jsonl', 'a')
    sim_probe = data.sim[torch.linspace(0, len(data.sim) - 1, min(8192, len(data.sim)), device=DEV).long()] if len(data.sim) else None

    def report(step, t0):
        r = dict(step=step, seconds=round(time.time() - t0))
        for name, idx in (('tims_val', data.tims['val']), ('msg_val', data.msg['val']), ('msg_test', data.msg['test'])):
            r[name] = evaluate(ema, data, idx, fold_mode)
        if sim_probe is not None:
            r['sim_probe'] = evaluate(ema, data, sim_probe, fold_mode)          # rows it trains on: fit of the simulated domain only
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + '\n')
        log.flush()
        return r

    ema_p, mod_p = list(ema.parameters()), list(model.parameters())
    t0 = time.time()
    best = (float('inf'), -1)
    hist = [report(0, t0)]
    real_s = Stream(data.real, n_real)
    sim_s = Stream(data.sim, n_sim) if n_sim else None
    run_loss, run_n = torch.zeros((), device=DEV), 0
    model.train()
    for step in range(total):
        idx = real_s.next()
        if sim_s is not None:
            idx = torch.cat([idx, sim_s.next()])
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        bt, t = data.batch(idx, aug=a.aug)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o, aux = model(bt)
        loss = fp_loss([*aux['int_preds'], o], t, fold_mode)[0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema_p, a.ema)
            torch._foreach_add_(ema_p, [p.detach() for p in mod_p], alpha=1 - a.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        run_loss += loss.detach()
        run_n += 1
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}/{total} | train loss {float(run_loss) / run_n:.4f} | lr {lr_at(step):.2e} | {(step + 1) / (time.time() - t0):.1f} it/s"
                  f" | real epochs {real_s.epochs} | sim epochs {sim_s.epochs if sim_s else 0}", flush=True)
            run_loss, run_n = torch.zeros((), device=DEV), 0
        if (step + 1) % every == 0 or step + 1 == total:
            r = report(step + 1, t0)
            hist.append(r)
            model.train()
            ck = dict(checkpoint_kind='mist_ema_release', step=step + 1, config=raw['config'], ema_model=ema.state_dict(),
                      ft=dict(args=vars(a), fold_mode=fold_mode, metrics=r, threshold=r['tims_val']['thr_count_matched']))
            torch.save(ck, out / 'last.ckpt')
            if r['tims_val']['loss'] < best[0]:
                best = (r['tims_val']['loss'], step + 1)
                torch.save(ck, out / 'best.ckpt')
    summ = dict(args=vars(a), fold_mode=fold_mode, agreement=agree, best_val_loss=best[0], best_step=best[1], total_steps=total, steps_per_eval=every,
                batch_real=n_real, batch_sim=n_sim, real_epochs_seen=real_s.epochs, sim_epochs_seen=sim_s.epochs if sim_s else 0,
                sim_info=data.sim_info, seconds=round(time.time() - t0), history=hist)
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print('TRAIN_DONE', round(time.time() - t0), 's | best step', best[1])


if __name__ == '__main__':
    main()

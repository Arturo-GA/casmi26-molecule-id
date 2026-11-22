"""P1: train one variant of the exact-mass binned model (see PROTOCOL.txt).

Environment:
  PM_NAME    run name (results/<name>.pt/.json, <name>_pairs.npy, <name>_train.json)
  PM_SCOPE   bench (S9 split: fit h>=0.22 and not NP panel; scores the s7 bench pairs) | all (every spectrum)
  PM_FP      raw1024 | norm1024 | norm4096    fingerprint used as target, for decoys and for bench candidates
             multi = broad fingerprint of p14_multifp.py (ecfp4 + informative bits of six more blocks)
             hyb4096 = normal form for train structures and panel-gate candidates, parsed form for the rest of the pool
  PM_LIST    weight of the listwise ranking loss (0 = BCE only);  PM_K decoys per spectrum
  PM_BCE     weight of the BCE term when PM_LIST > 0 (default bits/128)
  PM_AUG     1 = m/z jitter + weak-peak dropout;  PM_EPOCHS, PM_SEED, PM_H, PM_SAVE
  PM_WD, PM_LR  weight decay (1e-5) and peak learning rate (1e-3) of AdamW + OneCycle
  PM_PICK    best (epoch with the best validation ranking, default) | last (what a full-data model can use)
    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\exactmass_prod_20261121\\p1_train.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import hr_model as HM  # noqa: E402
from s3_increment import MONO, hsplit, keep_flag, parse_formula  # noqa: E402

DEV = 'cuda'
NAME = os.environ['PM_NAME']
SCOPE = os.environ.get('PM_SCOPE', 'bench')
FPSRC = os.environ.get('PM_FP', 'norm4096')
BITS = (json.loads((OUT / 'union_fpmulti_layout.json').read_text(encoding='utf-8'))['bits'] if FPSRC == 'multi'
        else int(FPSRC[-4:]))
LIST_W = float(os.environ.get('PM_LIST', '0'))
K = int(os.environ.get('PM_K', '31'))
BCE_W = float(os.environ.get('PM_BCE', str(BITS / 128.0 if LIST_W > 0 else 1.0)))
AUG = int(os.environ.get('PM_AUG', '0'))
EPOCHS = int(os.environ.get('PM_EPOCHS', '8'))
SEED = int(os.environ.get('PM_SEED', '0'))
H = int(os.environ.get('PM_H', '1024'))
SAVE = int(os.environ.get('PM_SAVE', '1'))
SMOKE = int(os.environ.get('PM_SMOKE', '0'))
WD = float(os.environ.get('PM_WD', '1e-5'))
LR = float(os.environ.get('PM_LR', '1e-3'))
PICK = os.environ.get('PM_PICK', 'best')      # best = epoch of best validation ranking; last = final epoch
A7 = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
BS = 1024


def unpack(p):
    """uint8 [..., bits/8] (np.packbits order) -> float32 [..., bits]"""
    sh = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    return ((p.unsqueeze(-1) >> sh) & 1).flatten(-2).float()


PD_CHUNK = 16


class PackedDot(torch.autograd.Function):
    """s[b,k] = sum_n bit(P[b,k])[n] * z[b,n] for packed candidates P (uint8). The unpacked candidates are rebuilt in
    the backward pass instead of being kept, so wide fingerprints fit in memory; exact float32 arithmetic."""

    @staticmethod
    def forward(ctx, P, z):
        ctx.save_for_backward(P)
        out = z.new_empty(P.shape[0], P.shape[1])
        for j in range(0, P.shape[1], PD_CHUNK):
            out[:, j:j + PD_CHUNK] = torch.bmm(unpack(P[:, j:j + PD_CHUNK]), z.unsqueeze(2)).squeeze(2)
        return out

    @staticmethod
    def backward(ctx, g):
        (P,) = ctx.saved_tensors
        gz = g.new_zeros(P.shape[0], P.shape[2] * 8)
        for j in range(0, P.shape[1], PD_CHUNK):
            gz += torch.bmm(g[:, j:j + PD_CHUNK].unsqueeze(1), unpack(P[:, j:j + PD_CHUNK])).squeeze(1)
        return None, gz


def load_union_fp(nT):
    if FPSRC == 'multi':
        return np.load(OUT / 'union_fpmulti_packed.npy')
    if FPSRC == 'raw1024':
        return np.concatenate([np.packbits(np.load(SRC / 'struct_fp.npy'), axis=1),
                               np.packbits(np.load(SRC / 'pool_fp.npy'), axis=1)])
    return np.load(OUT / f"union_fp{BITS}{'h' if FPSRC.startswith('hyb') else 'n'}_packed.npy")


def main():
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    log('config', dict(name=NAME, scope=SCOPE, fp=FPSRC, list_w=LIST_W, k=K, bce_w=BCE_W, aug=AUG, epochs=EPOCHS,
                       seed=SEED, hidden=H))
    # ------------------------------------------------------------------ structures (union = train rows, then pool rows)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'formula'])
    nT = len(sm)
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    kid = pd.factorize(ukey)[0]
    fcache, mass = {}, np.zeros(len(ukey))
    for i, f in enumerate(np.concatenate([sm.molecular_formula.values, pm.formula.values])):
        if f not in fcache:
            fcache[f] = sum(MONO.get(e, np.nan) * n for e, n in parse_formula(f).items())
        mass[i] = fcache[f]
    U_pack = load_union_fp(nT)
    assert U_pack.shape == (len(ukey), BITS // 8), U_pack.shape
    usable = ~np.isnan(mass) & (U_pack.any(1))
    order = np.where(usable)[0][np.argsort(mass[usable], kind='stable')]
    ms = mass[order]
    mt = np.where(usable[:nT], mass[:nT], 1.0)
    lo = np.searchsorted(ms, mt * (1 - 10e-6))
    hi = np.searchsorted(ms, mt * (1 + 10e-6))
    lo2 = np.searchsorted(ms, mt * (1 - 2000e-6))
    hi2 = np.searchsorted(ms, mt * (1 + 2000e-6))
    narrow = (hi - lo - 1) >= 8
    d_lo = np.where(narrow, lo, lo2)
    d_n = np.where(usable[:nT], np.where(narrow, hi - lo, hi2 - lo2), 0)
    log('union', len(ukey), 'usable', int(usable.sum()), 'train molecules with narrow window', float(narrow.mean()),
        'median decoys', float(np.median(d_n[d_n > 0]) - 1))
    # ------------------------------------------------------------------ spectra and split
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    is_np = sm.in_np_examples.values
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    pk = pd.read_parquet(SRC / 'packall_meta.parquet')
    mol = idx.reindex(pk.inchikey14.values).values.astype(np.int64)
    lib = pk.ingest_lib.values
    is180 = lib == 'enveda-180'
    isnpx = lib == 'enveda-np-examples'
    a7 = np.isin(pk.adduct.values, A7)
    kf = np.zeros(len(pk), bool)
    sub = pk[is180 & a7].rename(columns={'num_peaks': 'n_peaks'}).copy()
    sub['collision_energy_orig'] = sub.collision_energy_orig.astype(str).str.replace(';', ',', regex=False)
    kf[np.where(is180 & a7)[0]] = keep_flag(sub)
    ev_row = (is180 & a7 & kf & (h[mol] < 0.15) & ~is_np[mol]) | isnpx
    val_row = (h[mol] >= 0.15) & (h[mol] < 0.22) & ~is_np[mol]
    fit_row = (h[mol] >= 0.22) & ~is_np[mol] if SCOPE == 'bench' else np.ones(len(pk), bool)
    tr_rows = np.where(fit_row)[0]
    va_rows = rng.choice(np.where(val_row)[0], 20000, replace=False)
    ev_rows = np.where(ev_row)[0]
    if SMOKE:
        tr_rows = tr_rows[:60000]
    log('rows fit', len(tr_rows), 'val', len(va_rows), 'eval', len(ev_rows), '| fit molecules', len(np.unique(mol[tr_rows])))
    adducts = pk.adduct[fit_row].value_counts().index[:HM.N_ADDUCT].tolist()
    amap = {a: i for i, a in enumerate(adducts)}
    ad = pk.adduct.map(amap).fillna(HM.N_ADDUCT).astype(int).values
    ins = pk.instrument_type.fillna('').str.lower()
    fam = np.where(ins.str.contains('tims'), 0, np.where(ins.str.contains('orbitrap|qft|itft|ft|exactive'), 1,
                                                          np.where(ins.str.contains('tof'), 2, 3)))
    meta = np.zeros((len(pk), HM.N_META), np.float32)
    o = HM.N_ADDUCT + 5
    meta[np.arange(len(pk)), ad] = 1
    meta[np.arange(len(pk)), HM.N_ADDUCT + 1 + fam] = 1
    meta[:, o] = np.clip(np.nan_to_num(pk.ce_mean.values, nan=0.0), 0, 500) / 100
    meta[:, o + 1] = np.isfinite(pk.ce_mean.values)
    meta[:, o + 2] = np.clip(pk.ce_n.values, 0, 6) / 3.0
    meta[:, o + 3] = np.where(pk.ionization_mode.values == 'positive', 1.0, -1.0)
    meta[:, o + 4] = pk.precursor_mz.values / 1000.0
    g_mz = torch.tensor(np.load(SRC / 'packall_mz.npy'), device=DEV)
    g_it = torch.tensor(np.load(SRC / 'packall_it.npy'), device=DEV)
    g_pmz = torch.tensor(pk.precursor_mz.values.astype(np.float32), device=DEV)
    g_meta = torch.tensor(meta, device=DEV)
    g_mol = torch.tensor(mol, device=DEV)
    g_U = torch.tensor(U_pack, device=DEV)
    g_order = torch.tensor(order, device=DEV)
    g_kid = torch.tensor(kid, device=DEV)
    g_dlo = torch.tensor(d_lo, device=DEV)
    g_dn = torch.tensor(d_n, device=DEV)
    log('data on gpu', round(torch.cuda.memory_allocated() / 2 ** 30, 2), 'GiB')

    def decoys(m, k, gen=None):
        """union indices [b,k] of mass-window decoys of train molecules m, and a mask of usable ones."""
        n = g_dn[m]
        r = torch.rand(len(m), k, device=DEV, generator=gen)
        pos = g_dlo[m][:, None] + (r * n[:, None].clamp(min=1)).long().clamp(max=len(g_order) - 1)
        pos = torch.minimum(pos, (g_dlo[m] + n.clamp(min=1) - 1)[:, None])
        cand = g_order[pos]
        okd = (n[:, None] > 1) & (g_kid[cand] != g_kid[m][:, None])
        return cand, okd

    net = HM.HiRes(HM.N_META, H, BITS).to(DEV)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(0.05), device=DEV))
    params = list(net.parameters()) + ([log_scale] if LIST_W > 0 else [])
    tr = torch.tensor(tr_rows, device=DEV)
    va = torch.tensor(va_rows, device=DEV)
    evr = torch.tensor(ev_rows, device=DEV)
    spe = len(tr) // BS + 1
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * spe, pct_start=0.1)
    bce_f = torch.nn.functional.binary_cross_entropy_with_logits

    def val_metrics():
        """BCE and mean reciprocal rank of the true structure among 63 fixed mass-window decoys (validation rows)."""
        net.eval()
        gen = torch.Generator(device=DEV)
        gen.manual_seed(1234)
        tot, rr, nrr = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va), 2048):
                r = va[i:i + 2048]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = net(g_mz[r], g_it[r], g_pmz[r], g_meta[r]).float()
                m = g_mol[r]
                y = unpack(g_U[m])
                tot += bce_f(z, y).item() * len(r)
                cand, okd = decoys(m, 63, gen)
                s_t = (y * z).sum(1)
                vch = 21 if BITS <= 4096 else 7
                s_d = torch.cat([torch.bmm(unpack(g_U[cand[:, j:j + vch]]), z.unsqueeze(2)).squeeze(2)
                                 for j in range(0, 63, vch)], 1)
                rank = 1 + ((s_d > s_t[:, None]) & okd).sum(1) + 0.5 * ((s_d == s_t[:, None]) & okd).sum(1)
                has = okd.any(1)
                rr += (1.0 / rank[has]).sum().item()
                nrr += int(has.sum())
        return tot / len(va), rr / max(nrr, 1)

    um, inv = np.unique(mol[ev_rows], return_inverse=True)
    g_inv = torch.tensor(inv, device=DEV)
    cnt = torch.tensor(np.bincount(inv, minlength=len(um)), device=DEV, dtype=torch.float32)

    def eval_logits():
        """mean bit logits per evaluation molecule (over its evaluation spectra)."""
        net.eval()
        agg = torch.zeros(len(um), BITS, device=DEV)
        with torch.no_grad():
            for i in range(0, len(evr), 2048):
                r = evr[i:i + 2048]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = net(g_mz[r], g_it[r], g_pmz[r], g_meta[r]).float()
                agg.index_add_(0, g_inv[i:i + 2048], z)
        return (agg / cnt[:, None]).cpu().numpy()

    hist, best, best_state, best_sd = [], -1.0, None, None
    for ep in range(EPOCHS):
        net.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        tb = tl = 0.0
        for i in range(0, len(perm), BS):
            rows = perm[i:i + BS]
            m = g_mol[rows]
            mz, it = g_mz[rows], g_it[rows]
            if AUG:
                mz, it = HM.augment(mz, it)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = net(mz, it, g_pmz[rows], g_meta[rows])
            y = unpack(g_U[m])
            z = out.float()
            lb = bce_f(z, y)
            loss = BCE_W * lb
            if LIST_W > 0:
                cand, okd = decoys(m, K)
                s_t = (y * z).sum(1, keepdim=True)
                s_d = (PackedDot.apply(g_U[cand], z) if BITS > 4096
                       else torch.bmm(unpack(g_U[cand]), z.unsqueeze(2)).squeeze(2))
                lg = torch.cat([s_t, s_d.masked_fill(~okd, -1e9)], 1) * log_scale.exp().clamp(max=10.0)
                ll = torch.nn.functional.cross_entropy(lg, torch.zeros(len(rows), dtype=torch.long, device=DEV))
                loss = loss + LIST_W * ll
                tl += ll.item()
            loss.backward()
            opt.step()
            sched.step()
            tb += lb.item()
            if SMOKE and i // BS == 20:
                break
        vb, vr = val_metrics()
        hist.append(dict(epoch=ep + 1, train_bce=tb / spe, train_list=tl / spe, val_bce=vb, val_mrr63=vr,
                         scale=float(log_scale.detach().exp()), seconds=time.time() - t0))
        log('ep', ep + 1, 'train bce', round(tb / spe, 5), 'list', round(tl / spe, 4), 'val bce', round(vb, 5),
            'val mrr63', round(vr, 4), 'scale', round(float(log_scale.detach().exp()), 4))
        if SCOPE == 'bench' and (vr > best if PICK == 'best' else ep + 1 == EPOCHS):
            best = vr
            best_state = (ep + 1, eval_logits())
            if SAVE and not SMOKE and ep + 1 < EPOCHS:
                best_sd = {k: v.detach().half().cpu() for k, v in net.state_dict().items()}
        torch.cuda.empty_cache()
    cfg = dict(name=NAME, bits=BITS, hidden=H, cw=0.1, fine=1.0, adducts=adducts, fp=FPSRC, k_peaks=HM.K_PEAKS,
               scope=SCOPE, seed=SEED, epochs=EPOCHS, list_w=LIST_W, bce_w=BCE_W, aug=AUG, k=K, pick=PICK, wd=WD, lr=LR)
    if FPSRC == 'multi':                               # inference needs the raw indices of the kept bits
        lay = json.loads((OUT / 'union_fpmulti_layout.json').read_text(encoding='utf-8'))
        cfg.update(fp_layout=lay['version'], selected=lay['selected'])
    if SCOPE != 'bench':
        best_state = (EPOCHS, eval_logits())           # trained on these molecules: sanity only, not a measurement
    if SAVE and not SMOKE:
        if SCOPE == 'bench' and best_state[0] < EPOCHS:  # weights of the selected epoch, not of the last one
            net.load_state_dict({k: v.float() for k, v in best_sd.items()})
        cfg['saved_epoch'] = best_state[0]
        HM.save_model(net, cfg, OUT / f'{NAME}.pt')
        log('saved', f'{NAME}.pt', 'epoch', best_state[0])
    del g_mz, g_it, opt
    torch.cuda.empty_cache()
    # ------------------------------------------------------------------ score the bench pairs (s7 order)
    ep_best, logit = best_state
    pos = pd.Series(np.arange(len(um)), index=um)
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    qv, cv = pairs.q.values, pairs.c.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    score = np.zeros(len(pairs), np.float32)
    prior = np.zeros(len(pairs), np.float32)       # spectrum-independent part: mean logits over the E180 queries
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    mean_logit = logit[[pos[q] for q in qi.index[~qi.is_np.values] if q in pos.index]].mean(0)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if qv[a] in pos.index:
            f = np.unpackbits(U_pack[cv[a:b]], axis=1).astype(np.float32)
            score[a:b] = f @ logit[pos[qv[a]]]
            prior[a:b] = f @ mean_logit
    np.save(OUT / f'{NAME}_pairs.npy', score)
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)

    def bench(values):
        d = pairs[['q', 'is_true']].copy()
        d['s'] = values
        d['t'] = d[d.is_true].set_index('q').s.reindex(d.q.values).values
        g = d.assign(n_gt=d.s > d.t + 1e-9, n_eq=(d.s - d.t).abs() <= 1e-9).groupby('q')[['n_gt', 'n_eq']].sum()
        rank = 1 + g.n_gt + (g.n_eq - 1) / 2
        rr = pd.Series(np.where(rank <= 25, 1 / rank, 0.0), index=g.index)
        hh = half.reindex(rr.index)
        return {k: dict(n=int((hh == k).sum()), mrr=float(rr[hh == k].mean()), top1=float((rank[hh == k] < 1.5).mean()))
                for k in ('A', 'B', 'NP')}

    res, res_prior = bench(score), bench(prior)
    json.dump(dict(config=cfg, best_epoch=ep_best, history=hist, bench=res, bench_prior_only=res_prior,
                   fit_rows=int(len(tr_rows)), minutes=(time.time() - t0) / 60), open(OUT / f'{NAME}_train.json', 'w'), indent=1)
    log('BENCH', NAME, 'best epoch', ep_best, ' '.join(f"{k}: mrr {v['mrr']:.4f} top1 {v['top1']:.3f} (n={v['n']})" for k, v in res.items()))
    log('PRIOR-ONLY (mean logits, no spectrum)', ' '.join(f"{k}: mrr {v['mrr']:.4f}" for k, v in res_prior.items()))

if __name__ == '__main__':
    main()

"""S9: high-resolution (0.01 Da) spectral model trained on EVERY library with the scaffold-disjoint holdout,
as a complement to the public-recipe scorer (which stores m/z as float16, i.e. ~0.25 Da at m/z 250-500).

Scores the same realistic candidate pairs (tag s7) and writes results/s3_pairs_s9.parquet with SPEC_HRALL.
    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\col_signals_20261120\\s9_hires_all.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
sys.path.insert(0, str(HERE))
from s3_increment import hsplit, keep_flag  # noqa: E402

DEV = 'cuda'
EPOCHS = int(os.environ.get('S9_EPOCHS', '8'))
LOWRES = bool(int(os.environ.get('S9_LOWRES', '0')))   # control: no 0.01-Da bins, coarse bins of 0.25 Da
CW = 0.25 if LOWRES else 0.1
FINE = 0.0 if LOWRES else 1.0
SEED = int(os.environ.get('S9_SEED', '0'))
NAME = os.environ.get('S9_NAME', 'SPEC_LRALL' if LOWRES else 'SPEC_HRALL')
TAG = os.environ.get('S9_TAG', 's9lr' if LOWRES else 's9')
SRC = os.environ.get('S9_SRC', 's9' if LOWRES else 's7')
A7 = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
V_FF, V_FC, V_LF, V_LC = 100000, 10000, 50000, 5000
V = V_FF + V_FC + V_LF + V_LC


class HiRes(torch.nn.Module):
    def __init__(self, n_meta, h=1024, out=1024):
        super().__init__()
        self.inp = torch.nn.Linear(V, h, bias=False)
        self.inp_log = torch.nn.Linear(V_FF + V_FC, h, bias=False)
        self.meta = torch.nn.Linear(n_meta, h)
        self.body = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                        torch.nn.Dropout(0.2), torch.nn.Linear(h, out))

    def forward(self, mz, it, pmz, meta):
        b = mz.shape[0]
        valid = (mz > 0).float()
        itf = it.float()
        w = torch.sqrt(itf) * valid
        ff = ((mz - 20.0) / 0.01).floor().clamp(0, V_FF - 1).long()
        fc = V_FF + (mz / CW).floor().clamp(0, V_FC - 1).long()
        loss = pmz[:, None] - mz
        lv = valid * (loss > 0.5).float()
        lf = V_FF + V_FC + (loss / 0.01).floor().clamp(0, V_LF - 1).long()
        lc = V_FF + V_FC + V_LF + (loss / CW).floor().clamp(0, V_LC - 1).long()
        x = torch.zeros(b, V, device=mz.device)
        x.scatter_add_(1, torch.cat([ff, fc, lf, lc], 1), torch.cat([w * FINE, w, w * lv * FINE, w * lv], 1))
        lg = torch.log10(itf * 1e4 + 1.0) / 4.0 * valid
        xa = torch.zeros(b, V_FF + V_FC, device=mz.device)
        xa.scatter_add_(1, torch.cat([ff, fc], 1), torch.cat([lg * FINE, lg], 1))
        return self.body(self.inp(x) + self.inp_log(xa) + self.meta(meta))


def main():
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    sm = pd.read_parquet(R / 'struct_meta.parquet')
    nT = len(sm)
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    is_np = sm.in_np_examples.values
    pk = pd.read_parquet(R / 'packall_meta.parquet')
    mol = idx.reindex(pk.inchikey14.values).values.astype(np.int64)
    lib = pk.ingest_lib.values
    fit_row = (h[mol] >= 0.22) & ~is_np[mol]
    val_row = (h[mol] >= 0.15) & (h[mol] < 0.22) & ~is_np[mol]
    is180 = lib == 'enveda-180'
    isnpx = lib == 'enveda-np-examples'
    a7 = np.isin(pk.adduct.values, A7)
    kf = np.zeros(len(pk), bool)
    sub = pk[is180 & a7].rename(columns={'num_peaks': 'n_peaks'}).copy()
    sub['collision_energy_orig'] = sub.collision_energy_orig.astype(str).str.replace(';', ',', regex=False)
    kf[np.where(is180 & a7)[0]] = keep_flag(sub)
    ev_row = (is180 & a7 & kf & (h[mol] < 0.15) & ~is_np[mol]) | isnpx
    tr_rows = np.where(fit_row)[0]
    va_rows = np.where(val_row)[0]
    va_rows = np.random.default_rng(0).choice(va_rows, min(60000, len(va_rows)), replace=False)
    ev_rows = np.where(ev_row)[0]
    log('rows fit', len(tr_rows), 'val', len(va_rows), 'eval', len(ev_rows))
    # ---- metadata vector
    top = pk.adduct[fit_row].value_counts().index[:24].tolist()
    amap = {a: i for i, a in enumerate(top)}
    ad = pk.adduct.map(amap).fillna(24).astype(int).values
    ins = pk.instrument_type.fillna('').str.lower()
    fam = np.where(ins.str.contains('tims'), 0, np.where(ins.str.contains('orbitrap|qft|itft|ft|exactive'), 1,
                                                          np.where(ins.str.contains('tof'), 2, 3)))
    meta = np.zeros((len(pk), 25 + 4 + 5), np.float32)
    meta[np.arange(len(pk)), ad] = 1
    meta[np.arange(len(pk)), 25 + fam] = 1
    meta[:, 29] = np.clip(np.nan_to_num(pk.ce_mean.values, nan=0.0), 0, 500) / 100
    meta[:, 30] = np.isfinite(pk.ce_mean.values)
    meta[:, 31] = np.clip(pk.ce_n.values, 0, 6) / 3.0
    meta[:, 32] = np.where(pk.ionization_mode.values == 'positive', 1.0, -1.0)
    meta[:, 33] = pk.precursor_mz.values / 1000.0
    g_mz = torch.tensor(np.load(R / 'packall_mz.npy'), device=DEV)
    g_it = torch.tensor(np.load(R / 'packall_it.npy'), device=DEV)
    g_pmz = torch.tensor(pk.precursor_mz.values.astype(np.float32), device=DEV)
    g_meta = torch.tensor(meta, device=DEV)
    g_mol = torch.tensor(mol, device=DEV)
    g_fp = torch.tensor(np.load(R / 'struct_fp.npy'), device=DEV)
    log('data on gpu')
    net = HiRes(meta.shape[1]).to(DEV)
    tr = torch.tensor(tr_rows, device=DEV)
    va = torch.tensor(va_rows, device=DEV)
    evr = torch.tensor(ev_rows, device=DEV)
    steps = EPOCHS * (len(tr) // 1024 + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    best, best_logit, n_spec = 1e9, None, None
    for ep in range(EPOCHS):
        net.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        tot = 0.0
        for i in range(0, len(perm), 1024):
            rows = perm[i:i + 1024]
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = net(g_mz[rows], g_it[rows], g_pmz[rows], g_meta[rows])
                l = torch.nn.functional.binary_cross_entropy_with_logits(out, g_fp[g_mol[rows]].float())
            l.backward()
            opt.step()
            sched.step()
            tot += l.item()
        net.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            vl = float(np.mean([torch.nn.functional.binary_cross_entropy_with_logits(
                net(g_mz[r], g_it[r], g_pmz[r], g_meta[r]).float(), g_fp[g_mol[r]].float()).item()
                for r in (va[i:i + 4096] for i in range(0, len(va), 4096))]))
        log('HR ep', ep + 1, 'train', round(tot / (len(perm) / 1024), 4), 'val', round(vl, 4))
        if vl < best:
            best = vl
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                z = torch.cat([net(g_mz[r], g_it[r], g_pmz[r], g_meta[r]).float() for r in (evr[i:i + 4096] for i in range(0, len(evr), 4096))])
            zc, mc = z.cpu().numpy(), mol[ev_rows]
            del z
            agg = np.zeros((nT, 1024), np.float32)
            np.add.at(agg, mc, zc)
            n_spec = np.bincount(mc, minlength=nT).astype(np.float32)
            best_logit = agg / np.maximum(n_spec, 1)[:, None]
            del agg, zc
        torch.cuda.empty_cache()
    del g_mz, g_it, net, opt
    torch.cuda.empty_cache()
    # ---- score the candidate pairs
    U_fp = np.concatenate([np.load(R / 'struct_fp.npy'), np.load(R / 'pool_fp.npy')])
    pairs = pd.read_parquet(R / f's3_pairs_{SRC}.parquet')
    qv, cv = pairs.q.values, pairs.c.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    score = np.zeros(len(pairs), np.float32)
    for a, b in zip(bounds[:-1], bounds[1:]):
        score[a:b] = U_fp[cv[a:b]].astype(np.float32) @ best_logit[qv[a]]
    pairs[NAME] = score
    pairs.to_parquet(R / f's3_pairs_{TAG}.parquet')
    pd.read_parquet(R / 's3_queries_s7.parquet').to_parquet(R / f's3_queries_{TAG}.parquet')
    json.dump({'epochs': EPOCHS, 'best_val_bce': best, 'fit_rows': int(len(tr_rows)), 'eval_rows': int(len(ev_rows)),
               'queries_without_spectra': int((n_spec[np.unique(qv)] == 0).sum())}, open(R / f'{TAG}_build.json', 'w'), indent=1)
    log('S9 done')


if __name__ == '__main__':
    main()

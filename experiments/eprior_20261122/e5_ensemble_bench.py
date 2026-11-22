"""E5 (exploratory): does averaging several forward models sharpen the acquisition-profile likelihood?
Bench mode of e1_train.py (same split, thinned observables, original descriptors) with N seeds; the bench
likelihoods of the averaged prediction are evaluated with the p12 list re-ranking test.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e5_ensemble_bench.py HR_BENCH_NAME [n_seeds]
Output: results/e5_ensemble_bench.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PM = HERE.parent / 'exactmass_prod_20261121'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PM))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import ep_model as EP  # noqa: E402
import e1_train as E1  # noqa: E402
import p12_eprior_bench as P12  # noqa: E402
from s3_increment import hsplit, keep_flag  # noqa: E402

GRP = ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO']


def main():
    name = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    nT = len(sm)
    idx_of = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    in_e, in_np = sm.in_enveda180.values, sm.in_np_examples.values
    sp = pd.read_parquet(SRC / 'enveda_spectra.parquet')
    sp = sp[sp.adduct.isin(EP.A7)].copy()
    sp['collision_energy_orig'] = sp.collision_energy_orig.str.replace(';', ',', regex=False)
    e180 = sp[sp.ingest_lib == 'enveda-180']
    obs_thin = EP.observables(E1.spectra_tab(e180[keep_flag(e180)]), 'inchikey14')
    obs_np = EP.observables(E1.spectra_tab(sp[sp.ingest_lib == 'enveda-np-examples']), 'inchikey14')
    U_fp = np.concatenate([np.load(SRC / 'struct_fp.npy'), np.load(SRC / 'pool_fp.npy')])
    U_ds = np.concatenate([np.load(SRC / 'struct_desc.npy'), np.load(SRC / 'pool_desc.npy')])
    Y = np.full((nT, len(EP.TARGETS)), np.nan, np.float32)
    Y[idx_of[obs_thin.index].values] = obs_thin.values
    Y[idx_of[obs_np.index].values] = obs_np.values
    has = np.zeros(nT, bool)
    has[idx_of[obs_thin.index].values] = True
    has[idx_of[obs_np.index].values] = True
    fit_idx = np.where(in_e & (h >= 0.22) & ~in_np & has)[0]
    val_idx = np.where(in_e & (h >= 0.15) & (h < 0.22) & ~in_np & has)[0]
    d = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    cfg0 = dict(desc_mu=d[:nT][fit_idx].mean(0).tolist(), desc_sd=(d[:nT][fit_idx].std(0) + 1e-6).tolist())
    X = EP.design(U_ds, U_fp, cfg0)
    isbin = np.array([t in EP.BINARY for t in EP.TARGETS])
    Ps, cfgs = [], []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net, cfg, Yz = E1.train(X[:nT], Y, fit_idx, val_idx, log)
        Ps.append(EP.predict(net, X, 'cuda'))
        cfgs.append(cfg)
    pairs = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'is_true', 'SPEC_KIT'])
    hr = np.load(PM / 'results' / f'{name}_pairs.npy')
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    qv, cv = pairs.q.values, pairs.c.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    Yb = Y.copy()
    Yb[:, isbin] = np.nan_to_num(Yb[:, isbin], nan=0.0)
    res = {}
    for k in sorted({1, min(3, n_seeds), n_seeds}):
        P = np.mean(Ps[:k], axis=0)
        cfg = dict(cfgs[0])
        cfg.update(cfg0)
        # residual scales of the AVERAGED prediction on the validation molecules
        Yz = (Yb - np.asarray(cfg['ym'])) / np.asarray(cfg['ys'])
        rs = np.ones(len(EP.TARGETS), np.float32)
        for j in range(len(EP.TARGETS)):
            m = ~np.isnan(Yz[val_idx, j])
            if not isbin[j] and m.sum() > 20:
                rs[j] = (Yz[val_idx[m], j] - P[val_idx[m], j]).std()
        cfg['rs'] = rs.tolist()
        tix = {t: j for j, t in enumerate(EP.TARGETS)}
        for fam in ('ABS_MH', 'ABS_MmH'):
            cols = [tix[t] for t in EP.GROUPS[fam]]
            cfg['fam_sd'][fam] = float(np.nanstd(np.nanmean(Yz[val_idx][:, cols] - P[val_idx][:, cols], axis=1)))
        cols = {g: np.zeros(len(pairs), np.float32) for g in GRP}
        for a, b in zip(bounds[:-1], bounds[1:]):
            ll = EP.loglik(Yb[qv[a]], P[cv[a:b]], cfg)
            for g in GRP:
                cols[g][a:b] = ll[g]
        df = pd.DataFrame({'q': qv, 'is_true': pairs.is_true.values, 'SPEC_KIT': pairs.SPEC_KIT.values, 'HR': hr})
        for g in GRP:
            df[g] = cols[g]
        r2 = float(np.median([1 - ((Yz[val_idx, j][~np.isnan(Yz[val_idx, j])] - P[val_idx, j][~np.isnan(Yz[val_idx, j])]) ** 2).mean()
                              / Yz[val_idx, j][~np.isnan(Yz[val_idx, j])].var() for j in range(len(EP.TARGETS)) if not isbin[j] and (~np.isnan(Yz[val_idx, j])).sum() > 50]))
        for base_col in ('SPEC_KIT', 'HR'):
            qs, Xl, M, T = P12.build_lists(df[['q', 'is_true', base_col] + GRP].copy(), base_col)
            hh = half.reindex(qs).values
            A, B = hh == 'A', hh == 'B'
            base = np.where(T >= 0, 1.0 / np.maximum(T + 1, 1), 0.0)
            c4 = [GRP.index(n) for n in ('ENERGY', 'SHAPE', 'ABS', 'RATIO')]
            g, lam = P12.fit(Xl[A], M[A], T[A], c4)
            d1, ci1 = P12.ci(P12.rr_after(Xl[B], M[B], T[B], c4, g, lam, True) - base[B])
            d0, ci0 = P12.ci(P12.rr_after(Xl[B], M[B], T[B], c4, g, lam, False) - base[B])
            res[f'{k} models | base {base_col}'] = dict(median_val_r2=r2, keep1=dict(delta=d1, ci95=ci1), free=dict(delta=d0, ci95=ci0),
                                                        gamma=g, lam=[float(v) for v in lam])
            print(f'{k} models | base {base_col:8s} | median val R2 {r2:.3f} | ENERGY+SHAPE+ABS+RATIO keep1 {d1:+.4f} [{ci1[0]:+.4f},{ci1[1]:+.4f}] free {d0:+.4f}', flush=True)
    (OUT / 'e5_ensemble_bench.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

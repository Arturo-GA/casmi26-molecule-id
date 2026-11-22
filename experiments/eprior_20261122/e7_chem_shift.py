"""E7: does the forward model extrapolate to chemistry it has not seen?  (protocol addendum E7)
Two bench forward models, same seed: REF (usual fit) and SHIFT (fit and validation restricted to the most synthetic
half of enveda-180, NP_Score < median). List re-ranking gain with the adopted weights and the leader kept, by
NP-likeness band of the true molecule.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e7_chem_shift.py
Output: results/e7_chem_shift.json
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
LAM = dict(ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17)
GAMMA = 1.5


def ci(d, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return float(d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    nT = len(sm)
    idx_of = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    in_e, in_np = sm.in_enveda180.values, sm.in_np_examples.values
    npl_t = pd.read_parquet(OUT / 'e6b_struct_npl.parquet').drop_duplicates('inchikey14').set_index('inchikey14').npl
    npl = npl_t.reindex(sm.inchikey14.values).values
    cut = float(np.nanmedian(npl[in_e]))
    hi_cut = float(np.nanpercentile(npl[in_e], 90))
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
    fit_ref = np.where(in_e & (h >= 0.22) & ~in_np & has)[0]
    val_ref = np.where(in_e & (h >= 0.15) & (h < 0.22) & ~in_np & has)[0]
    low = npl < cut
    arms = {'REF': (fit_ref, val_ref), 'SHIFT': (fit_ref[low[fit_ref]], val_ref[low[val_ref]])}
    if len(sys.argv) > 1 and sys.argv[1] == 'desc':     # exploratory: global descriptors only (no fingerprint bits)
        arms = {'REF': arms['REF'], 'SHIFT': arms['SHIFT'], 'REF_D': arms['REF'], 'SHIFT_D': arms['SHIFT']}
    isbin = np.array([t in EP.BINARY for t in EP.TARGETS])
    pairs = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'is_true', 'SPEC_KIT'])
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    qv, cv = pairs.q.values, pairs.c.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    Yb = Y.copy()
    Yb[:, isbin] = np.nan_to_num(Yb[:, isbin], nan=0.0)
    c4 = [GRP.index(n) for n in LAM]
    lam = np.array([LAM[GRP[i]] for i in c4], np.float32)
    res = {'median_cut': cut, 'p90_cut': hi_cut}
    rr = {}
    for arm, (fit_idx, val_idx) in arms.items():
        torch.manual_seed(0)
        np.random.seed(0)
        d = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
        cfg0 = dict(desc_mu=d[:nT][fit_idx].mean(0).tolist(), desc_sd=(d[:nT][fit_idx].std(0) + 1e-6).tolist())
        X = EP.design(U_ds, U_fp, cfg0)
        if arm.endswith('_D'):
            X = X.copy()
            X[:, EP.N_DESC:] = 0.0
        net, cfg, Yz = E1.train(X[:nT], Y, fit_idx, val_idx, log)
        cfg.update(cfg0)
        P = EP.predict(net, X, 'cuda')
        cols = {g: np.zeros(len(pairs), np.float32) for g in GRP}
        for a, b in zip(bounds[:-1], bounds[1:]):
            ll = EP.loglik(Yb[qv[a]], P[cv[a:b]], cfg)
            for g in GRP:
                cols[g][a:b] = ll[g]
        df = pd.DataFrame({'q': qv, 'is_true': pairs.is_true.values, 'SPEC_KIT': pairs.SPEC_KIT.values})
        for g in GRP:
            df[g] = cols[g]
        qs, Xl, M, T = P12.build_lists(df, 'SPEC_KIT')
        B = half.reindex(qs).values == 'B'
        base = np.where(T >= 0, 1.0 / np.maximum(T + 1, 1), 0.0)
        after = P12.rr_after(Xl, M, T, c4, GAMMA, lam, True)
        rr[arm] = pd.Series((after - base)[B], index=qs[B])
        res[arm] = dict(fit=int(len(fit_idx)), val=int(len(val_idx)),
                        median_val_r2=float(np.median(list(cfg['val_r2'].values()))))
        log(arm, 'fit', len(fit_idx), 'val', len(val_idx), 'median val R2', round(res[arm]['median_val_r2'], 3))
    q_npl = pd.Series(npl_t.reindex(qi.key.reindex(rr['REF'].index).values).values, index=rr['REF'].index)
    bands = {'NP_Score < median (seen by both)': q_npl < cut,
             'median <= NP_Score < p90': (q_npl >= cut) & (q_npl < hi_cut),
             'NP_Score >= p90 (unseen by SHIFT)': q_npl >= hi_cut,
             'NP_Score >= 0 (unseen by SHIFT)': q_npl >= 0}
    print(f'half B n={len(q_npl)} | median cut {cut:+.2f} | p90 {hi_cut:+.2f}')
    for bname, m in bands.items():
        m = m.values
        r = dict(n=int(m.sum()))
        for arm in arms:
            dd, c = ci(rr[arm].values[m])
            r[arm] = dict(delta=dd, ci95=c)
        if 'SHIFT_D' in arms:
            print(f"  {bname:36s} n={r['n']:5d} | descriptors only: REF_D {r['REF_D']['delta']:+.4f} [{r['REF_D']['ci95'][0]:+.4f},{r['REF_D']['ci95'][1]:+.4f}] | "
                  f"SHIFT_D {r['SHIFT_D']['delta']:+.4f} [{r['SHIFT_D']['ci95'][0]:+.4f},{r['SHIFT_D']['ci95'][1]:+.4f}] | "
                  f"retained {100 * r['SHIFT_D']['delta'] / r['REF_D']['delta']:.0f} %")
        dd, c = ci(rr['SHIFT'].values[m] - rr['REF'].values[m])
        r['SHIFT_minus_REF'] = dict(delta=dd, ci95=c)
        r['retained'] = float(r['SHIFT']['delta'] / r['REF']['delta']) if r['REF']['delta'] else None
        res[bname] = r
        print(f"  {bname:36s} n={r['n']:5d} | REF {r['REF']['delta']:+.4f} [{r['REF']['ci95'][0]:+.4f},{r['REF']['ci95'][1]:+.4f}] | "
              f"SHIFT {r['SHIFT']['delta']:+.4f} [{r['SHIFT']['ci95'][0]:+.4f},{r['SHIFT']['ci95'][1]:+.4f}] | "
              f"SHIFT-REF {r['SHIFT_minus_REF']['delta']:+.4f} [{r['SHIFT_minus_REF']['ci95'][0]:+.4f},{r['SHIFT_minus_REF']['ci95'][1]:+.4f}] | "
              f"retained {100 * r['retained']:.0f} %")
    name = 'e7_chem_shift_desc.json' if 'SHIFT_D' in arms else 'e7_chem_shift.json'
    (OUT / name).write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""P10: how should the spectra of one molecule be combined?  (adduct and collision-energy columns as reliability)

The adopted model scores a molecule with the MEAN of the bit logits over its spectra. With the bench model
(never saw the evaluation molecules) this script computes, per evaluation molecule, the score of every candidate
under every single spectrum, and compares aggregation rules:
  mean of logits (adopted) | mean of per-spectrum z-scores | max | weighted by condition (adduct x energy) with
  weights fitted on bench half A | best single condition.
It also reports the ranking quality of single spectra by adduct and by collision energy.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p10_aggregation.py MODEL
Output: results/p10_aggregation_<model>.json, results/p10_rows_<model>.parquet (per spectrum: reciprocal rank)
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
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import hr_model as HM  # noqa: E402
import rankfuse as RF  # noqa: E402
from s3_increment import hsplit, keep_flag  # noqa: E402

DEV = 'cuda'
A7 = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']


def main():
    t0 = time.time()
    name = sys.argv[1]
    net, cfg = HM.load_model(OUT / f'{name}.pt', DEV)
    bits = cfg['bits']
    kind = {'norm': 'n', 'hyb4': 'h'}[cfg['fp'][:4]]
    U = np.load(OUT / f'union_fp{bits}{kind}_packed.npy')
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    nT = len(sm)
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    is_np = sm.in_np_examples.values
    pk = pd.read_parquet(SRC / 'packall_meta.parquet')
    mol = idx.reindex(pk.inchikey14.values).values.astype(np.int64)
    lib = pk.ingest_lib.values
    is180, isnpx = lib == 'enveda-180', lib == 'enveda-np-examples'
    a7 = np.isin(pk.adduct.values, A7)
    kf = np.zeros(len(pk), bool)
    sub = pk[is180 & a7].rename(columns={'num_peaks': 'n_peaks'}).copy()
    sub['collision_energy_orig'] = sub.collision_energy_orig.astype(str).str.replace(';', ',', regex=False)
    kf[np.where(is180 & a7)[0]] = keep_flag(sub)
    ev_rows = np.where((is180 & a7 & kf & (h[mol] < 0.15) & ~is_np[mol]) | isnpx)[0]
    amap = {a: i for i, a in enumerate(cfg['adducts'])}
    ad = pk.adduct.map(amap).fillna(HM.N_ADDUCT).astype(int).values
    ins = pk.instrument_type.fillna('').str.lower()
    fam = np.where(ins.str.contains('tims'), 0, np.where(ins.str.contains('orbitrap|qft|itft|ft|exactive'), 1,
                                                          np.where(ins.str.contains('tof'), 2, 3)))
    o = HM.N_ADDUCT + 5
    meta = np.zeros((len(ev_rows), HM.N_META), np.float32)
    r = ev_rows
    meta[np.arange(len(r)), ad[r]] = 1
    meta[np.arange(len(r)), HM.N_ADDUCT + 1 + fam[r]] = 1
    meta[:, o] = np.clip(np.nan_to_num(pk.ce_mean.values[r], nan=0.0), 0, 500) / 100
    meta[:, o + 1] = np.isfinite(pk.ce_mean.values[r])
    meta[:, o + 2] = np.clip(pk.ce_n.values[r], 0, 6) / 3.0
    meta[:, o + 3] = np.where(pk.ionization_mode.values[r] == 'positive', 1.0, -1.0)
    meta[:, o + 4] = pk.precursor_mz.values[r] / 1000.0
    mzs = np.load(SRC / 'packall_mz.npy', mmap_mode='r')
    its = np.load(SRC / 'packall_it.npy', mmap_mode='r')
    g_mz = torch.tensor(np.asarray(mzs[r]), device=DEV)
    g_it = torch.tensor(np.asarray(its[r]).astype(np.float32), device=DEV)
    g_pmz = torch.tensor(pk.precursor_mz.values[r].astype(np.float32), device=DEV)
    g_meta = torch.tensor(meta, device=DEV)
    with torch.no_grad():
        Z = torch.cat([net(g_mz[i:i + 2048], g_it[i:i + 2048], g_pmz[i:i + 2048], g_meta[i:i + 2048]).float()
                       for i in range(0, len(r), 2048)])
    print('per-spectrum logits', tuple(Z.shape), f'[{time.time() - t0:.0f}s]', flush=True)
    cond = pd.DataFrame({'row': r, 'mol': mol[r], 'adduct': pk.adduct.values[r],
                         'ce': np.where(pk.ce_n.values[r] > 1, 'merged', np.round(np.nan_to_num(pk.ce_mean.values[r], nan=-1)).astype(int).astype(str))})
    cond['cell'] = cond.adduct + '|' + cond.ce
    rows_of = cond.groupby('mol').indices
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    qv, cv, tv = pairs.q.values, pairs.c.values, pairs.is_true.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    g_U = torch.tensor(U, device=DEV)
    sh = torch.arange(7, -1, -1, device=DEV, dtype=torch.uint8)
    row_rr = np.zeros(len(r), np.float32)
    store = {}                                    # q -> (S [rows, cands] z-scored per row, truth index, row positions)
    for a, b in zip(bounds[:-1], bounds[1:]):
        q = int(qv[a])
        if q not in rows_of or not tv[a:b].any():
            continue
        ri = rows_of[q]
        F = ((g_U[torch.tensor(cv[a:b], device=DEV)].unsqueeze(-1) >> sh) & 1).flatten(-2).float()
        S = (Z[torch.tensor(ri, device=DEV)] @ F.T)
        ti = int(np.flatnonzero(tv[a:b])[0])
        rank = 1 + (S > S[:, ti:ti + 1]).sum(1)
        row_rr[ri] = torch.where(rank <= 25, 1.0 / rank, torch.zeros_like(rank, dtype=torch.float)).cpu().numpy()
        Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        store[q] = (S.cpu().numpy(), Sz.cpu().numpy(), ti, ri)
    cond['rr'] = row_rr
    cond['half'] = half.reindex(cond.mol.values).values
    cond = cond[cond.mol.isin(list(store))]
    cond.to_parquet(OUT / f'p10_rows_{name}.parquet')
    print('molecules', len(store), f'[{time.time() - t0:.0f}s]', flush=True)
    res = {}
    print('\nSINGLE SPECTRUM, mean reciprocal rank@25 of the answer (n spectra)')
    for hname in ('B', 'NP'):
        d = cond[cond.half == hname]
        res[f'single_by_adduct_{hname}'] = {k: [float(v.rr.mean()), int(len(v))] for k, v in d.groupby('adduct')}
        res[f'single_by_ce_{hname}'] = {k: [float(v.rr.mean()), int(len(v))] for k, v in d.groupby('ce')}
        print(f' {hname} by adduct:', '  '.join(f'{k} {v[0]:.3f} ({v[1]})' for k, v in sorted(res[f'single_by_adduct_{hname}'].items(), key=lambda x: -x[1][1])))
        print(f' {hname} by energy:', '  '.join(f'{k} {v[0]:.3f} ({v[1]})' for k, v in sorted(res[f'single_by_ce_{hname}'].items(), key=lambda x: -x[1][1])))
    # condition weights fitted on half A: weight = mean single-spectrum reciprocal rank of the cell (shrunk)
    dA = cond[cond.half == 'A']
    cell = dA.groupby('cell').rr.agg(['mean', 'size'])
    prior = dA.rr.mean()
    wcell = ((cell['mean'] * cell['size'] + prior * 50) / (cell['size'] + 50)).to_dict()
    cell_of = dict(zip(cond.row, cond.cell))
    row_ids = r

    def rr_of(score, ti):
        rank = 1 + int((score > score[ti]).sum())
        return 1.0 / rank if rank <= 25 else 0.0

    out = {k: [] for k in ('mean_logit', 'mean_z', 'max_z', 'weighted_z', 'weighted_z_sq', 'best_cell_only', 'n_spec')}
    hh = []
    for q, (S, Sz, ti, ri) in store.items():
        w = np.array([wcell.get(cell_of[row_ids[i]], prior) for i in ri])
        out['mean_logit'].append(rr_of(S.mean(0), ti))
        out['mean_z'].append(rr_of(Sz.mean(0), ti))
        out['max_z'].append(rr_of(Sz.max(0), ti))
        out['weighted_z'].append(rr_of((Sz * w[:, None]).sum(0), ti))
        out['weighted_z_sq'].append(rr_of((Sz * (w ** 2)[:, None]).sum(0), ti))
        out['best_cell_only'].append(rr_of(Sz[int(np.argmax(w))], ti))
        out['n_spec'].append(len(ri))
        hh.append(half[q])
    hh = np.array(hh)
    n_spec = np.array(out.pop('n_spec'))
    print('\nAGGREGATION over the spectra of a molecule (MRR@25; delta vs mean of logits)')
    for hname in ('B', 'NP'):
        m = hh == hname
        base = np.array(out['mean_logit'])[m]
        res[f'aggregation_{hname}'] = {}
        line = f' {hname} n={int(m.sum())} spectra/molecule {n_spec[m].mean():.2f}:'
        for k, v in out.items():
            v = np.array(v)[m]
            d, ci = RF.paired_ci(v - base)
            res[f'aggregation_{hname}'][k] = dict(mrr=float(v.mean()), delta=d, ci95=ci)
            line += f' {k} {v.mean():.4f}' + ('' if k == 'mean_logit' else f' ({d:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}])')
        print(line)
        by_n = {int(k): float(np.array(out['mean_logit'])[m & (n_spec == k)].mean()) for k in sorted(set(n_spec[m])) if (m & (n_spec == k)).sum() >= 30}
        res[f'mean_logit_by_n_spectra_{hname}'] = by_n
        print(f'   mean-of-logits MRR by number of spectra: {by_n}')
    res['cell_weights_top'] = dict(sorted(wcell.items(), key=lambda x: -x[1])[:12])
    (OUT / f'p10_aggregation_{name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

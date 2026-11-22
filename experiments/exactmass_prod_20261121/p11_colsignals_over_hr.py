"""P11: do the acquisition-column signals of COL-SIGNALS (adduct pattern, absolute intensity, ratios, energy
dependence, shape) add to the HR model in the campaign of the hidden test (enveda-180, thinned spectra)?

Same pairs and forward-model likelihoods as experiments/col_signals_20261120 (S3/S7): the forward models never saw
the evaluation scaffolds. Base = HR bench model (never saw them either). Weights: listwise fit on half A,
reported on half B (and on the 250 natural products, whose library used other acquisition protocols).

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p11_colsignals_over_hr.py NAME
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import s3_fuse as SF  # noqa: E402

GRP = ['PATTERN', 'ABS', 'RATIO', 'ENERGY', 'SHAPE', 'ISO']


def main():
    name = sys.argv[1]
    df = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'is_true'] + GRP)
    df['HR'] = np.load(OUT / f'{name}_pairs.npy')
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    qi = qi[qi.index.isin(df.q.unique())]
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if SF.hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    qcodes, quniq = pd.factorize(df.q.values)
    nq = len(quniq)
    qc = torch.as_tensor(qcodes, device=SF.DEV)
    tr = torch.as_tensor(np.flatnonzero(df.is_true.values), device=SF.DEV)
    hq = half.reindex(quniq).values
    # per-query standardisation of every column
    Z = {}
    for c in ['HR'] + GRP:
        v = torch.as_tensor(df[c].values.astype(np.float64), device=SF.DEV)
        n = torch.zeros(nq, device=SF.DEV, dtype=torch.float64).index_add_(0, qc, torch.ones_like(v))
        mu = torch.zeros(nq, device=SF.DEV, dtype=torch.float64).index_add_(0, qc, v) / n
        sd = (torch.zeros(nq, device=SF.DEV, dtype=torch.float64).index_add_(0, qc, (v - mu[qc]) ** 2) / n).sqrt().clamp(min=1e-6)
        Z[c] = ((v - mu[qc]) / sd[qc]).float()
    inA = torch.as_tensor(np.isin(qcodes, np.flatnonzero(hq == 'A')), device=SF.DEV)

    def evaluate(cols):
        F = torch.stack([Z[c] for c in cols], 1)
        # fit on half A only: restrict rows, remap queries
        rows = torch.nonzero(inA).squeeze(1)
        qa = qc[rows]
        ua, inv = torch.unique(qa, return_inverse=True)
        tmask = torch.zeros(len(df), dtype=torch.bool, device=SF.DEV)
        tmask[tr] = True
        tra = torch.nonzero(tmask[rows]).squeeze(1)
        w, _ = SF.fit_weights(F[rows], inv, tra, len(ua))
        s = (F * torch.as_tensor(w, device=SF.DEV)).sum(1)
        rk = SF.ranks(s.cpu().numpy(), qc, tr, nq)
        return np.where(rk <= 25, 1.0 / rk, 0.0), w

    base, _ = evaluate(['HR'])
    combos = {'HR + PATTERN': ['HR', 'PATTERN'], 'HR + ENERGY': ['HR', 'ENERGY'], 'HR + ABS': ['HR', 'ABS'],
              'HR + RATIO': ['HR', 'RATIO'], 'HR + SHAPE': ['HR', 'SHAPE'], 'HR + ISO': ['HR', 'ISO'],
              'HR + PATTERN + ENERGY': ['HR', 'PATTERN', 'ENERGY'],
              'HR + PATTERN + ENERGY + RATIO': ['HR', 'PATTERN', 'ENERGY', 'RATIO'],
              'HR + all six': ['HR'] + GRP, 'six signals without HR': GRP}
    rng = np.random.default_rng(0)
    res = {'HR alone': {h: float(base[hq == h].mean()) for h in ('B', 'NP')}}
    print(f"HR alone: E180-B {base[hq == 'B'].mean():.4f} (n={int((hq == 'B').sum())}) | NP {base[hq == 'NP'].mean():.4f}")
    for label, cols in combos.items():
        rr, w = evaluate(cols)
        row = {'weights': {c: float(x) for c, x in zip(cols, w)}}
        line = f'{label:32s}'
        for h in ('B', 'NP'):
            d = (rr - base)[hq == h]
            boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            row[h] = dict(mrr=float(rr[hq == h].mean()), delta=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                          top1=float((rr[hq == h] == 1).mean()))
            line += f" | {h}: {rr[hq == h].mean():.4f} ({d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f},{np.percentile(boot, 97.5):+.4f}])"
        res[label] = row
        print(line, '| w', ' '.join(f'{c}:{x:.2f}' for c, x in zip(cols, w)))
    (OUT / f'p11_colsignals_over_{name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

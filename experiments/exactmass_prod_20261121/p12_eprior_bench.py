"""P12: an acquisition-profile prior ("EPRIOR") in the shape the public pipeline can take.

The public 0.50 notebooks re-order ranks 2-25 of each final list by  -GAMMA*ln(rank) + LAM*loglik  where loglik is
the likelihood of the molecule's ADDUCT PATTERN under a structure->pattern model (their APRIOR layer; my PATTERN).
This script measures the same construction for the other acquisition observables of COL-SIGNALS: ENERGY
(precursor survival and yield across 20/40/60 eV), SHAPE (entropy, depth, number of fragments), ABS (absolute
intensity from base_peak_intensity) and RATIO (intensity ratios between adducts).

Bench: enveda-180 evaluation molecules (thinned spectra, scaffolds unseen by the forward models and by the base
scorer), candidates within +-10 ppm; the base list is the top 25 of a base order (HR bench model, or the weaker
public-recipe scorer to test transfer). gamma and the lambdas are fitted on half A (listwise likelihood) and all
numbers are reported on half B.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p12_eprior_bench.py NAME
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
from s3_fuse import hsplit  # noqa: E402

GRP = ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO']
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def build_lists(df, base_col, top=25):
    """per query: the top-`top` candidates by base score -> arrays [n_q, top] (padded), truth position or -1."""
    df = df.sort_values(['q', base_col], ascending=[True, False], kind='stable')
    df['pos'] = df.groupby('q').cumcount()
    d = df[df.pos < top]
    qs = d.q.unique()
    qpos = pd.Series(np.arange(len(qs)), index=qs)
    n = len(qs)
    X = np.zeros((n, top, len(GRP)), np.float32)
    M = np.zeros((n, top), bool)
    T = np.full(n, -1, np.int64)
    qi, pi = qpos[d.q.values].values, d.pos.values
    X[qi, pi] = d[GRP].values
    M[qi, pi] = True
    tt = d[d.is_true]
    T[qpos[tt.q.values].values] = tt.pos.values
    return qs, X, M, T


def fit(X, M, T, cols, gamma_fixed=None):
    """softmax over the list with score = -gamma*ln(rank) + sum lambda_g * ll_g ; returns gamma, lambdas."""
    ok = T >= 0
    x = torch.tensor(X[ok][:, :, cols], device=DEV)
    m = torch.tensor(M[ok], device=DEV)
    t = torch.tensor(T[ok], device=DEV)
    lr = torch.log(torch.arange(1, X.shape[1] + 1, device=DEV, dtype=torch.float32))[None, :]
    th = torch.zeros(len(cols) + 1, device=DEV, requires_grad=True)
    with torch.no_grad():
        th[0] = np.log(1.5)
        th[1:] = np.log(0.05)
    opt = torch.optim.LBFGS([th], lr=0.5, max_iter=300, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        g = torch.exp(th[0]) if gamma_fixed is None else torch.tensor(float(gamma_fixed), device=DEV)
        s = -g * lr + (x * torch.exp(th[1:])).sum(2)
        s = s.masked_fill(~m, -1e9)
        loss = torch.nn.functional.cross_entropy(s, t)
        loss.backward()
        return loss

    opt.step(closure)
    g = float(torch.exp(th[0])) if gamma_fixed is None else float(gamma_fixed)
    return g, torch.exp(th[1:]).detach().cpu().numpy()


def rr_after(X, M, T, cols, gamma, lam, keep1):
    lr = np.log(np.arange(1, X.shape[1] + 1, dtype=np.float32))[None, :]
    s = -gamma * lr + (X[:, :, cols] * lam).sum(2)
    s = np.where(M, s, -1e9)
    if keep1:
        s[:, 0] = 1e9
    order = np.argsort(-s, axis=1, kind='stable')
    pos = np.argmax(order == T[:, None], axis=1) + 1
    return np.where(T >= 0, 1.0 / pos, 0.0)


def ci(d, seed=0):
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return float(d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    name = sys.argv[1]
    df = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'is_true', 'SPEC_KIT'] + GRP + ['ISO'])
    df['HR'] = np.load(OUT / f'{name}_pairs.npy')
    train_only = len(sys.argv) > 2 and sys.argv[2] == 'train_candidates'
    if train_only:                       # control: every candidate is a train structure (same form as the answer)
        df = df[df.c < 275810]
        df = df[df.groupby('q').is_true.transform('size') >= 3]
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    res = {}
    combos = {'ENERGY': ['ENERGY'], 'SHAPE': ['SHAPE'], 'ABS': ['ABS'], 'RATIO': ['RATIO'], 'PATTERN (public APRIOR analogue)': ['PATTERN'],
              'ENERGY+SHAPE': ['ENERGY', 'SHAPE'], 'ENERGY+SHAPE+ABS+RATIO': ['ENERGY', 'SHAPE', 'ABS', 'RATIO'],
              'PATTERN+ENERGY+SHAPE+ABS+RATIO': ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO']}
    fitted = {}
    for base_col in ('HR', 'SPEC_KIT'):
        qs, X, M, T = build_lists(df[['q', 'is_true', base_col] + GRP].copy(), base_col)
        h = half.reindex(qs).values
        A, B = h == 'A', h == 'B'
        base = np.where(T >= 0, 1.0 / np.maximum(T + 1, 1), 0.0)
        print(f"\nBASE ORDER = {base_col}: half B n={int(B.sum())} MRR@25 {base[B].mean():.4f} top1 {(T[B] == 0).mean():.3f} answer in top 25 {(T[B] >= 0).mean():.3f}")
        res[base_col] = {'n_B': int(B.sum()), 'base_mrr': float(base[B].mean()), 'base_top1': float((T[B] == 0).mean())}
        for label, names in combos.items():
            cols = [GRP.index(n) for n in names]
            if base_col == 'HR':
                g, lam = fit(X[A], M[A], T[A], cols)
                fitted[label] = (g, lam)
            g_hr, lam_hr = fitted[label]
            g_own, lam_own = fit(X[A], M[A], T[A], cols)
            row = {}
            line = f'  {label:34s}'
            for tag, (g, lam) in (('own fit', (g_own, lam_own)), ('HR-fit weights, gamma 1.5', (1.5, lam_hr))):
                if base_col == 'HR' and tag != 'own fit':
                    g, lam = 1.5, lam_hr
                for keep1 in (True, False):
                    rr = rr_after(X[B], M[B], T[B], cols, g, lam, keep1)
                    d, c = ci(rr - base[B])
                    row[f'{tag} | keep1={keep1}'] = dict(gamma=float(g), lam={n: float(v) for n, v in zip(names, lam)}, delta=d, ci95=c)
                    line += f" | {tag[:7]} keep1={str(keep1)[0]}: {d:+.4f} [{c[0]:+.4f},{c[1]:+.4f}]"
            res[base_col][label] = row
            print(line)
            print(f"      gamma {g_own:.2f} lambdas " + ' '.join(f'{n}:{v:.3f}' for n, v in zip(names, lam_own)))
    (OUT / f"p12_eprior_bench_{name}{'_train_candidates' if train_only else ''}.json").write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""EXP102 B-2: manufacture divergence by swapping ranks 1 and 2 only where the head's margin is ~0.

This is not an attempt to be right - it is an attempt to be DIFFERENT at near-zero cost. Where the
rank-1 head cannot tell the two candidates apart, p(truth at 1) should equal p(truth at 2), so swapping
them is free in expectation while changing the head on every row it touches.

Margin used: the difference in neural_score between the rank-1 and rank-2 candidates, which is the
scorer the neural rank-1 swap itself ranks with. Measured only on the 357 leakage-free molecules
(p294 + p63); np250 is excluded because 248 of its 250 truths are in the official train.

Protocol: deciles of |margin| with Wilson intervals for p1 and p2; the cut is chosen on half A
(stratified by group) and validated on half B; delta MRR by paired bootstrap. Also stacked on the
no-STRAT replica, which is the other B candidate.
Bar: at least 50 heads changed and no more than 0.005 lost on the 357.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

OUT = ROOT / 'exp100/out'
NREP = 2000


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pairs(replica):
    sub = pd.read_csv(OUT / replica / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(OUT / 'w_base/neural_candidate_features.parquet',
                         columns=['molecule_id', 'metric_key', 'neural_score'])
    ev['molecule_id'] = ev.molecule_id.astype(str)
    ev['metric_key'] = ev.metric_key.astype(str)
    ev = ev.drop_duplicates(['molecule_id', 'metric_key'])
    sc = {(m, k): float(v) for m, k, v in ev.itertuples(index=False)
          if v is not None and np.isfinite(v)}
    rows = []
    for m, s in sub.iloc[:, :2].values:
        if m not in p7.LAB or p7.LAB[m][1] == 'np250':
            continue
        L = [t for t in s.split(';') if t][:25]
        if len(L) < 2:
            continue
        K = [p7.mk(x) for x in L]
        a, b = sc.get((m, K[0])), sc.get((m, K[1]))
        if a is None or b is None:
            continue
        tr = p7.LAB[m][0]
        rows.append({'molecule_id': m, 'grupo': p7.LAB[m][1], 'L': L, 'K': K,
                     'absmargin': abs(a - b),
                     'rr': p7.rr(K, tr),
                     'rr_sw': p7.rr([K[1], K[0]] + K[2:], tr),
                     'at1': int(tr == K[0]), 'at2': int(tr == K[1])})
    return pd.DataFrame(rows)


def deciles(d):
    print('  decile of |margin| | n | truth at 1 (95%) | truth at 2 (95%) | p1 - p2')
    q = pd.qcut(d.absmargin, 10, labels=False, duplicates='drop')
    for i in sorted(q.dropna().unique()):
        s = d[q == i]
        n = len(s); k1 = int(s.at1.sum()); k2 = int(s.at2.sum())
        l1, h1 = wilson(k1, n); l2, h2 = wilson(k2, n)
        print(f'   {int(i)+1:2d} |{n:4d} | {k1/n:.2f} [{l1:.2f},{h1:.2f}] | '
              f'{k2/n:.2f} [{l2:.2f},{h2:.2f}] | {(k1-k2)/n:+.2f}  '
              f'(|margin| <= {s.absmargin.max():.3f})')


def evaluate(d, cut, label, rng):
    sel = (d.absmargin <= cut).to_numpy()
    rr = d.rr.to_numpy(); rr_sw = d.rr_sw.to_numpy()
    new = np.where(sel, rr_sw, rr)
    heads = int((sel & ((d.at1 | d.at2).to_numpy() | True)).sum())   # every selected row swaps its head
    delta = new.mean() - rr.mean()
    diff = new - rr
    reps = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(NREP)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f'  {label}: cut |margin| <= {cut:.3f} | heads changed {heads} of {len(d)} | '
          f'dMRR {delta:+.5f} 95% [{lo:+.5f}, {hi:+.5f}] | '
          f'truths lost {int((sel & d.at1.to_numpy().astype(bool)).sum())}, '
          f'gained {int((sel & d.at2.to_numpy().astype(bool)).sum())}')
    return heads, delta, lo, hi


def main():
    for replica, name in (('w_base', 'A = 59637501'), ('w_nostrat', 'sin STRAT = 59681180')):
        p = OUT / replica / 'submission.csv'
        if not p.is_file():
            continue
        d = pairs(replica)
        print(f'\n=== {name} ({replica}) ===')
        print(f'pairs with a head margin on the clean panel: {len(d)} | '
              f'truth at 1: {int(d.at1.sum())} | at 2: {int(d.at2.sum())} | MRR {d.rr.mean():.5f}')
        deciles(d)
        rng = np.random.default_rng(23)
        half = np.zeros(len(d), bool)
        for _, ix in d.groupby('grupo').groups.items():
            pos = np.array([d.index.get_loc(i) for i in ix])
            half[rng.permutation(pos)[:len(pos) // 2]] = True
        A, B_ = d[half], d[~half]
        cuts = np.quantile(d.absmargin, [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
        print('  choosing the cut on half A (want heads changed high, dMRR not below -0.005):')
        best = None
        for c in cuts:
            h, dl, lo, hi = evaluate(A, c, f'half A', rng)
            score = (h if dl >= -0.005 else -1)
            if best is None or score > best[0]:
                best = (score, c)
        c = best[1]
        print(f'  -> cut chosen on A: {c:.3f}')
        h, dl, lo, hi = evaluate(B_, c, 'half B (held out)', rng)
        hf, dlf, lof, hif = evaluate(d, c, 'all 357 clean', rng)
        ok = (hf >= 50 and dlf >= -0.005)
        print(f'  bar (>=50 heads changed and no worse than -0.005 on the 357): '
              f'{"PASSES" if ok else "FAILS"}')


if __name__ == '__main__':
    main()

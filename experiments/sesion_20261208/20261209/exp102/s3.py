"""EXP102 S-3: is there a gated rule that swaps final ranks 1 and 2 and wins?

Where the score actually is: 69 of 607 panel truths sit at rank 2 (+0.057 if all were won) while 335 are
already correct at rank 1 (each worth 0.00165, so breaking three costs 0.0049 - five times the margin to
bronze). A swap rule is therefore only interesting if it is PRECISE, not if it is clever.

Every feature here already exists in the replay's own evidence tables, so nothing new is trained:
  per candidate - library_max, ice, gl, proxy_gl, neural_score/cos/fp/std, n_spectra, n_adducts, and the
  rank each separate channel gave it (main, prefusion, engine2, pubchem, baseline).
For the pair (c1 = final rank 1, c2 = final rank 2) each feature becomes a difference or a count of
channels that prefer c2.

Honest protocol: the panel is split in two halves stratified by group; every candidate rule is scored on
half A and the single best is then measured on half B, which it has never seen. A rule that only works
on the half it was chosen on is reported as the overfit it is. The bar set for shipping: precision >= 70%
and at least 4 net positive swaps on the held-out half.
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
CHAN = ['main_rank', 'prefusion_rank', 'engine2_rank', 'pubchem_rank', 'baseline_rank']
NUM = ['library_max', 'ice', 'gl', 'proxy_gl', 'neural_score', 'neural_cos', 'neural_fp', 'neural_std']


def build():
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(W / 'neural_candidate_features.parquet')
    ev['molecule_id'] = ev.molecule_id.astype(str)
    ev['metric_key'] = ev.metric_key.astype(str)
    ev = ev.drop_duplicates(['molecule_id', 'metric_key'])
    by = {m: g.set_index('metric_key') for m, g in ev.groupby('molecule_id')}

    rows = []
    for m, s in sub.iloc[:, :2].values:
        if m not in p7.LAB or m not in by:
            continue
        L = [t for t in s.split(';') if t][:25]
        if len(L) < 2:
            continue
        k1, k2 = p7.mk(L[0]), p7.mk(L[1])
        t = by[m]
        if k1 not in t.index or k2 not in t.index:
            continue
        a, b = t.loc[k1], t.loc[k2]
        tr = p7.LAB[m][0]
        r = {'molecule_id': m, 'grupo': p7.LAB[m][1],
             'label': 1 if tr == k2 else (0 if tr == k1 else -1)}
        for c in NUM:
            va = pd.to_numeric(a.get(c), errors='coerce')
            vb = pd.to_numeric(b.get(c), errors='coerce')
            va = float(va) if va is not None and np.isfinite(va) else np.nan
            vb = float(vb) if vb is not None and np.isfinite(vb) else np.nan
            r['d_' + c] = vb - va
            r['a_' + c] = va
        pref = 0
        for c in CHAN:
            va, vb = pd.to_numeric(a.get(c), errors='coerce'), pd.to_numeric(b.get(c), errors='coerce')
            if np.isfinite(va) and np.isfinite(vb) and vb < va:
                pref += 1
        r['prefer2'] = pref
        rows.append(r)
    return pd.DataFrame(rows)


def rules():
    """(name, predicate) over a dataframe: every gate is a conjunction of thresholds on existing features."""
    out = []
    for p in (2, 3, 4):
        for ns in (0.0, 0.25, 0.5, 1.0):
            for lm in (0.3, 0.5, 0.8, 1.01):
                out.append((f'prefer2>={p} & d_neural_score>{ns} & a_library_max<{lm}',
                            lambda d, p=p, ns=ns, lm=lm: (d.prefer2 >= p)
                            & (d.d_neural_score.fillna(-9) > ns)
                            & (d.a_library_max.fillna(0) < lm)))
    for gl in (0.0, 0.1, 0.3):
        for p in (2, 3):
            out.append((f'prefer2>={p} & d_gl>{gl}',
                        lambda d, p=p, gl=gl: (d.prefer2 >= p) & (d.d_gl.fillna(-9) > gl)))
            out.append((f'prefer2>={p} & d_ice>{gl}',
                        lambda d, p=p, gl=gl: (d.prefer2 >= p) & (d.d_ice.fillna(-9) > gl)))
    for c in ('d_neural_cos', 'd_neural_fp', 'd_proxy_gl'):
        for th in (0.0, 0.05, 0.15):
            out.append((f'prefer2>=3 & {c}>{th}',
                        lambda d, c=c, th=th: (d.prefer2 >= 3) & (d[c].fillna(-9) > th)))
    return out


def score(d, sel):
    """net swaps and precision among the decided cases"""
    s = d[sel]
    win = int((s.label == 1).sum())
    lose = int((s.label == 0).sum())
    neutral = int((s.label == -1).sum())
    dec = win + lose
    return win, lose, neutral, (win / dec if dec else np.nan), win - lose


def main():
    d = build()
    print(f'pairs built {len(d)} | truth at rank 2 {int((d.label == 1).sum())} | '
          f'truth at rank 1 {int((d.label == 0).sum())} | neither {int((d.label == -1).sum())}')
    print(f'feature coverage: d_neural_score {d.d_neural_score.notna().mean():.0%}, '
          f'd_gl {d.d_gl.notna().mean():.0%}, d_ice {d.d_ice.notna().mean():.0%}, '
          f'prefer2 median {int(d.prefer2.median())}')
    print('\nhow often each channel count prefers rank 2, by label')
    print(pd.crosstab(d.prefer2, d.label).to_string(), flush=True)

    rng = np.random.default_rng(7)
    half = np.zeros(len(d), bool)
    for _, ix in d.groupby('grupo').groups.items():
        ix = np.array([d.index.get_loc(i) for i in ix])
        half[rng.permutation(ix)[:len(ix) // 2]] = True
    A, B = d[half], d[~half]
    print(f'\nhalf A {len(A)} (truth at 2: {int((A.label==1).sum())}) | '
          f'half B {len(B)} (truth at 2: {int((B.label==1).sum())})')

    res = []
    for name, f in rules():
        wa, la, na, pa, neta = score(A, f(A))
        res.append((neta, pa if pa == pa else 0, name, f, wa, la, na))
    res.sort(key=lambda r: (-r[0], -r[1]))
    print('\nbest rules on half A (net, precision, fired, name)')
    for net, prec, name, f, wa, la, na in res[:8]:
        print(f'  net {net:+d}  prec {prec:.2f}  fired {wa+la+na:3d} (win {wa} lose {la} neutral {na})  {name}')

    net, prec, name, f, *_ = res[0]
    wb, lb, nb, pb, netb = score(B, f(B))
    print(f'\nthe rule chosen on A, measured on half B it never saw:\n  {name}')
    print(f'  fired on {wb+lb+nb} molecules: {wb} win, {lb} lose, {nb} neutral')
    print(f'  precision {pb if pb == pb else float("nan"):.2f} | net swaps {netb:+d}')
    gain = sum(0.5 for _ in range(wb)) - sum(0.5 for _ in range(lb))
    print(f'  MRR effect on half B: {gain / len(B):+.5f} over its {len(B)} molecules')
    print(f'\n  bar to ship: precision >= 0.70 and net >= 4 on held-out -> '
          f'{"PASSES" if (pb == pb and pb >= 0.7 and netb >= 4) else "FAILS"}')


if __name__ == '__main__':
    main()

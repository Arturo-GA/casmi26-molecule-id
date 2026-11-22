"""E3b: value of each likelihood group of the current bench forward model as a list re-ranker (ranks 2-25,
leader kept / free), including the CELL group (which energy levels were recorded). Same test as p12.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e3_groups.py HR_BENCH_NAME
Output: results/e3_groups.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PM = HERE.parent / 'exactmass_prod_20261121'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(PM))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import p12_eprior_bench as P12  # noqa: E402
from s3_fuse import hsplit  # noqa: E402

GRP = ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO', 'CELL']
P12.GRP = GRP


def main():
    name = sys.argv[1]
    old = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'is_true', 'SPEC_KIT'])
    new = pd.read_parquet(OUT / 'bench_ll.parquet')
    df = pd.DataFrame({'q': old.q.values, 'is_true': old.is_true.values, 'SPEC_KIT': old.SPEC_KIT.values,
                       'HR': np.load(PM / 'results' / f'{name}_pairs.npy')})
    for g in GRP:
        df[g] = new[g].values
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    combos = {'CELL': ['CELL'], 'PATTERN': ['PATTERN'], 'ENERGY+SHAPE+ABS+RATIO': ['ENERGY', 'SHAPE', 'ABS', 'RATIO'],
              'ENERGY+SHAPE+ABS+RATIO+CELL': ['ENERGY', 'SHAPE', 'ABS', 'RATIO', 'CELL'],
              'all six': ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO', 'CELL']}
    res = {}
    for base_col in ('SPEC_KIT', 'HR'):
        qs, X, M, T = P12.build_lists(df[['q', 'is_true', base_col] + GRP].copy(), base_col)
        h = half.reindex(qs).values
        A, B = h == 'A', h == 'B'
        base = np.where(T >= 0, 1.0 / np.maximum(T + 1, 1), 0.0)
        ref = None
        for label, names in combos.items():
            cols = [GRP.index(n) for n in names]
            g, lam = P12.fit(X[A], M[A], T[A], cols)
            rr1 = P12.rr_after(X[B], M[B], T[B], cols, g, lam, True)
            rr0 = P12.rr_after(X[B], M[B], T[B], cols, g, lam, False)
            d1, c1 = P12.ci(rr1 - base[B])
            d0, c0 = P12.ci(rr0 - base[B])
            row = dict(gamma=g, lam={n: float(v) for n, v in zip(names, lam)}, keep1=dict(delta=d1, ci95=c1), free=dict(delta=d0, ci95=c0))
            if label == 'ENERGY+SHAPE+ABS+RATIO':
                ref = (rr1, rr0)
            if label == 'ENERGY+SHAPE+ABS+RATIO+CELL':
                dd1, cc1 = P12.ci(rr1 - ref[0])
                dd0, cc0 = P12.ci(rr0 - ref[1])
                row['cell_increment'] = dict(keep1=dict(delta=dd1, ci95=cc1), free=dict(delta=dd0, ci95=cc0))
            res[f'{base_col} | {label}'] = row
            print(f"base {base_col:8s} {label:28s} keep1 {d1:+.4f} [{c1[0]:+.4f},{c1[1]:+.4f}] free {d0:+.4f} | gamma {g:.2f} "
                  + ' '.join(f'{n}:{v:.2f}' for n, v in zip(names, lam))
                  + (f" | CELL adds keep1 {row['cell_increment']['keep1']['delta']:+.4f} [{row['cell_increment']['keep1']['ci95'][0]:+.4f},{row['cell_increment']['keep1']['ci95'][1]:+.4f}] free {row['cell_increment']['free']['delta']:+.4f}" if 'cell_increment' in row else ''))
    (OUT / 'e3_groups.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

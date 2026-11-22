"""E2: the likelihoods computed by ep_model.py (bench forward model) against the COL-SIGNALS columns that p12
measured: column correlations and the same list re-ranking test (ranks 2-25, leader kept) on half B.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e2_parity.py HR_BENCH_NAME
Output: results/e2_parity.json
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

GRP = P12.GRP


def main():
    name = sys.argv[1]
    old = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'is_true', 'SPEC_KIT'] + GRP)
    new = pd.read_parquet(OUT / 'bench_ll.parquet')
    assert len(old) == len(new)
    hr = np.load(PM / 'results' / f'{name}_pairs.npy')
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    res = {'column_correlation_old_new': {g: float(np.corrcoef(old[g].values, new[g].values)[0, 1]) for g in GRP}}
    print('correlation old vs new likelihood columns:', {g: round(v, 4) for g, v in res['column_correlation_old_new'].items()})
    combos = {'PATTERN': ['PATTERN'], 'ENERGY+SHAPE+ABS+RATIO': ['ENERGY', 'SHAPE', 'ABS', 'RATIO'],
              'all five': ['PATTERN', 'ENERGY', 'SHAPE', 'ABS', 'RATIO']}
    for src_name, src in (('old (COL-SIGNALS)', old), ('new (ep_model)', new)):
        df = pd.DataFrame({'q': old.q.values, 'is_true': old.is_true.values, 'SPEC_KIT': old.SPEC_KIT.values, 'HR': hr})
        for g in GRP:
            df[g] = src[g].values
        for base_col in ('HR', 'SPEC_KIT'):
            qs, X, M, T = P12.build_lists(df[['q', 'is_true', base_col] + GRP].copy(), base_col)
            h = half.reindex(qs).values
            A, B = h == 'A', h == 'B'
            base = np.where(T >= 0, 1.0 / np.maximum(T + 1, 1), 0.0)
            for label, names in combos.items():
                cols = [GRP.index(n) for n in names]
                g, lam = P12.fit(X[A], M[A], T[A], cols)
                out = {}
                for keep1 in (True, False):
                    d, ci = P12.ci(P12.rr_after(X[B], M[B], T[B], cols, g, lam, keep1) - base[B])
                    out[f'keep1={keep1}'] = dict(delta=d, ci95=ci)
                res[f'{src_name} | base {base_col} | {label}'] = dict(gamma=g, lam={n: float(v) for n, v in zip(names, lam)}, **out)
                print(f"{src_name:18s} base {base_col:8s} {label:24s} keep1: {out['keep1=True']['delta']:+.4f} "
                      f"[{out['keep1=True']['ci95'][0]:+.4f},{out['keep1=True']['ci95'][1]:+.4f}]  free: {out['keep1=False']['delta']:+.4f} | gamma {g:.2f} "
                      + ' '.join(f'{n}:{v:.2f}' for n, v in zip(names, lam)))
    (OUT / 'e2_parity.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

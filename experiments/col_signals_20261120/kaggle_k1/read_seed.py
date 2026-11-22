"""Paired reading of one K1 seed: MRR@25 of each arm minus C0 on the three evaluation sets, with bootstrap CI.
usage: .venv/Scripts/python.exe -I experiments/col_signals_20261120/kaggle_k1/read_seed.py output_s1 1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def rr(df):
    col = [c for c in df.columns if 'rank' in c.lower()][0]
    r = df[col].values.astype(float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def main():
    d, seed = HERE / sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(0)
    for s in ('KIT_ALL', 'E180_THIN', 'NP'):
        base = pd.read_csv(d / f'ranks_C0_{s}_seed{seed}.csv')
        key = base.columns[0]
        b = rr(base)
        line = [f'{s:10s} n={len(b):5d} C0 {b.mean():.4f}']
        for arm in ('T0', 'T1', 'T2', 'T3'):
            f = d / f'ranks_{arm}_{s}_seed{seed}.csv'
            if not f.is_file():
                continue
            t = pd.read_csv(f)
            assert (t[key].values == base[key].values).all()
            dl = rr(t) - b
            boot = dl[rng.integers(0, len(dl), (2000, len(dl)))].mean(1)
            line.append(f'{arm} {dl.mean():+.4f} [{np.percentile(boot, 2.5):+.4f},{np.percentile(boot, 97.5):+.4f}]')
        print(' | '.join(line))


if __name__ == '__main__':
    main()

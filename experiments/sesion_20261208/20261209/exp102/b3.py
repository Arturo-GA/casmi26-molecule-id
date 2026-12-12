"""EXP102 B-3: A against B on the 248 np250 molecules whose truth IS in the official train.

If A (59637501) wins where the library can simply recall the answer, and B (59681180, no STRAT) wins
where it cannot (the 357 leakage-free molecules), then the two finals are not two guesses at the same
question - they cover opposite regimes, and the pair is justified on evidence rather than on taste.

Paired bootstrap over molecules, 2000 replicas, plus how many heads differ.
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
TRAIN = r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\train.parquet'
NREP = 2000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [t for t in s.split(';') if t][:25] for m, s in d.iloc[:, :2].values if m in p7.LAB}


def boot(diff, rng, label):
    reps = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(NREP)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f'  {label}: dMRR (B - A) {diff.mean():+.5f} 95% [{lo:+.5f}, {hi:+.5f}] | '
          f'P(B worse than A) = {(reps < 0).mean():.3f}')


def main():
    plain = set(pd.read_parquet(TRAIN, columns=['inchikey14']).inchikey14.astype(str))
    A = lists_of(OUT / 'w_base/submission.csv')
    B = lists_of(OUT / 'w_nostrat/submission.csv')
    rng = np.random.default_rng(31)

    groups = {
        'np250 memorizado (verdad en el train)':
            [m for m in A if m in B and p7.LAB[m][1] == 'np250' and p7.LAB[m][0] in plain],
        '357 limpias (p294 + p63)':
            [m for m in A if m in B and p7.LAB[m][1] != 'np250'],
        'las 607 completas':
            [m for m in A if m in B],
    }
    for label, ms in groups.items():
        if not ms:
            continue
        ra = np.array([p7.rr([p7.mk(s) for s in A[m]], p7.LAB[m][0]) for m in ms])
        rb = np.array([p7.rr([p7.mk(s) for s in B[m]], p7.LAB[m][0]) for m in ms])
        heads = sum(1 for m in ms if A[m][:1] != B[m][:1])
        print(f'\n{label}: {len(ms)} molecules | A {ra.mean():.5f} | B {rb.mean():.5f} | '
              f'heads differ {heads}')
        boot(rb - ra, rng, 'paired bootstrap')


if __name__ == '__main__':
    main()

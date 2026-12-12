"""EXP102 W-1: how many list positions hold a candidate OUTSIDE the precursor mass window, and is the truth ever one?

The metric only rewards the truth, and the truth's neutral mass matches the precursor by construction
(timsTOF error, a few ppm). So a candidate whose exact mass sits far outside that window is a position
that can almost never pay - dead weight, but at a GOOD rank, not at 23-25. That makes swapping it for an
in-window candidate worth roughly 1/rank instead of the 1/24 a tail insertion can earn, which is the
first thing measured today with a double-digit multiplier on it.

This measures the two numbers that decide whether that swap is safe:
  1. per list, how many of the 25 positions are outside +-10 ppm (and +-25 / +-50 ppm, to be fair to
     adduct and isotope mistakes), and at which ranks they sit;
  2. how often the TRUTH itself is outside the window - every such case is a list the swap would harm.
Reported for all 607 and for the short-window rows (<= 10 pool candidates in the window) separately.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
MW = {}


def mw(s):
    if s not in MW:
        m = Chem.MolFromSmiles(s)
        MW[s] = float(ExactMolWt(m)) if m is not None else None
    return MW[s]


def main():
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: [t for t in s.split(';') if t][:25] for m, s in sub.iloc[:, :2].values if m in p7.LAB}
    eq = pd.read_parquet(W / 'effective_query_spectra.parquet',
                         columns=['molecule_id', 'precursor_mz', 'adduct'])
    eq['nm'] = pd.to_numeric(eq.precursor_mz, errors='coerce') - eq.adduct.map(ADD)
    eq = eq[np.isfinite(eq.nm) & (eq.nm > 50)]
    NM = {str(k): float(v) for k, v in eq.groupby('molecule_id').nm.median().items()}
    pool = pd.read_parquet(ROOT / 'research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet',
                           columns=['key', 'mass']).sort_values('mass')
    pmass = pool.mass.to_numpy()

    out = {t: [] for t in (10, 25, 50)}
    rank_hist = np.zeros(26)
    truth_out = {t: 0 for t in (10, 25, 50)}
    truth_in_list = 0
    short, nm_missing = [], 0
    for m, L in lists.items():
        nm = NM.get(m)
        if not nm:
            nm_missing += 1
            continue
        i = np.searchsorted(pmass, nm * (1 - 10e-6))
        j = np.searchsorted(pmass, nm * (1 + 10e-6))
        if j - i <= 10:
            short.append(m)
        ppm = []
        for s in L:
            w = mw(s)
            ppm.append(abs((w - nm) / nm * 1e6) if w else 1e9)
        ppm = np.array(ppm)
        for t in out:
            out[t].append(int((ppm > t).sum()))
        for r, p in enumerate(ppm, 1):
            if p > 10:
                rank_hist[min(r, 25)] += 1
        K = [p7.mk(s) for s in L]
        tr = p7.LAB[m][0]
        if tr in K:
            truth_in_list += 1
            tp = ppm[K.index(tr)]
            for t in out:
                truth_out[t] += int(tp > t)

    n = len(out[10])
    print(f'lists measured {n} (no neutral mass for {nm_missing}) | short-window lists (<=10 pool '
          f'candidates in +-10 ppm) {len(short)}')
    for t in (10, 25, 50):
        v = np.array(out[t])
        print(f'  positions beyond +-{t} ppm: mean {v.mean():.2f} of 25, median {int(np.median(v))}, '
              f'lists with >=1: {int((v > 0).sum())}, total {int(v.sum())} of {25*n}')
    print(f'\ntruth present in the list in {truth_in_list} of {n}; of those, the truth itself is outside:')
    for t in (10, 25, 50):
        print(f'  +-{t} ppm: {truth_out[t]}')
    nz = [(r, int(c)) for r, c in enumerate(rank_hist) if c and r]
    print('\nranks holding an out-of-window (>10 ppm) candidate, rank: count')
    print('  ' + '  '.join(f'{r}:{c}' for r, c in nz))


if __name__ == '__main__':
    main()

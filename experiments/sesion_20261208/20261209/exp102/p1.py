"""EXP102 P-1 feasibility: can HSQC-Atlas structures absent from our pool be inserted as tail candidates?

For each of the 607 panel molecules, takes the median neutral mass (precursor_mz - adduct) as the
MASS-TOP8 cell does, then counts Atlas-absent structures inside +-10 ppm. Reports how crowded those
windows are (a window with hundreds of hits needs ranking before insertion, one with a handful does
not) and whether the 3 panel truths that are Atlas-absent fall inside their own molecule's window -
i.e. whether this route would actually have found them.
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
sys.path.insert(0, r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\tools')
import p7  # noqa: E402
import metric_key as MK  # noqa: E402

ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
TEST = ROOT / 'exp100/out/w_base/effective_query_spectra.parquet'  # the replay's own query spectra (covers all 607)
ATLAS = HERE / 'hsqc_atlas/structures.csv'
POOL = ROOT / 'research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet'


def main():
    eq = pd.read_parquet(TEST, columns=['molecule_id', 'precursor_mz', 'adduct'])
    eq['nm'] = pd.to_numeric(eq.precursor_mz, errors='coerce') - eq.adduct.map(ADD)
    eq = eq[np.isfinite(eq.nm) & (eq.nm > 50)]
    neutral = {str(k): float(v) for k, v in eq.groupby('molecule_id').nm.median().items()}
    panel = [m for m in p7.LAB if m in neutral]
    print(f'panel molecules {len(p7.LAB)}, with a neutral mass in test.parquet {len(panel)}')

    a = pd.read_csv(ATLAS)
    a['k14'] = a.inchikey.astype(str).str[:14]
    pk = set(pd.read_parquet(POOL, columns=['key']).key.astype(str))
    ab = a[~a.k14.isin(pk)].drop_duplicates('k14')
    rows = []
    for s, k in zip(ab.smiles_final.astype(str), ab.k14):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        rows.append((k, s, float(ExactMolWt(m)), MK.metric_key(s)))
    ab = pd.DataFrame(rows, columns=['k14', 'smiles', 'mass', 'mkey']).sort_values('mass').reset_index(drop=True)
    mass = ab.mass.to_numpy()
    print(f'insertable atlas structures (absent from pool, parseable) {len(ab)}')

    counts, found = [], []
    truth_hit = []
    for m in panel:
        nm = neutral[m]
        lo, hi = nm * (1 - 10e-6), nm * (1 + 10e-6)
        i, j = np.searchsorted(mass, lo), np.searchsorted(mass, hi)
        counts.append(j - i)
        t = p7.LAB[m][0]
        if t in set(ab.mkey.iloc[i:j]):
            truth_hit.append((m, j - i))
    c = np.array(counts)
    print(f'atlas candidates in the +-10 ppm window: molecules with >=1: {int((c > 0).sum())} of {len(c)}')
    print(f'  median over those {int(np.median(c[c > 0])) if (c > 0).any() else 0}, '
          f'mean {c[c > 0].mean():.1f}, max {c.max()}')
    for t in (1, 2, 3, 5, 10, 25):
        print(f'  molecules with <= {t} candidates (and >=1): {int(((c > 0) & (c <= t)).sum())}')
    print(f'\npanel truths recovered by this route: {len(truth_hit)} -> {truth_hit}')


if __name__ == '__main__':
    main()

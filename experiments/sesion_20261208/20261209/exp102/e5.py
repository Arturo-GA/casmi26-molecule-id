"""EXP102 E-5: how much of the CLEAN panel is inside the external libraries?

E-4 found 215 of the 607 panel truths among MassBank-harmonized structures. That number decides whether a
TAU sweep on the panel can be interpreted at all: if a panel truth sits in the library, lowering TAU
"rescues" it by matching the panel against its own reference spectrum, and the precision of the extra
firings says nothing about the hidden test. np250 is already known to be memorised from train, so the
question that matters is the 357 clean molecules (p294 + p63).
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

D = Path(r'C:\casmi_data\datasets')
A = D / 'taeyangg4/casmi26-extlib-gnps-full/ext_meta.parquet'
B = D / 'samartalwar/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'


def main():
    lab = p7.LAB
    groups = {m: v[1] for m, v in lab.items()}
    truth = {m: v[0] for m, v in lab.items()}
    clean = [m for m in lab if groups[m] != 'np250']
    print(f'panel {len(lab)} | clean {len(clean)} | np250 {len(lab) - len(clean)}')

    # Source A, after the pipeline's own NIST filter
    a = pd.read_parquet(A, columns=['inchikey14', 'source_library'])
    nist = a['source_library'].astype(str).str.contains('NIST', case=False, na=False)
    a_keys_all = set(a.inchikey14.astype(str).str[:14])
    a_keys_clean = set(a.loc[~nist, 'inchikey14'].astype(str).str[:14])
    a_keys_nistonly = set(a.loc[nist, 'inchikey14'].astype(str).str[:14])

    # Source B: metric keys of its structures
    b = pd.read_parquet(B, columns=['smiles'])
    b_keys = {p7.mk(s) for s in b.smiles.astype(str).drop_duplicates()}

    def tally(keys, label):
        rows = []
        for name, ids in (('607', list(lab)), ('clean 357', clean),
                          ('p294', [m for m in lab if groups[m] == 'p294']),
                          ('p63', [m for m in lab if groups[m] == 'p63']),
                          ('np250', [m for m in lab if groups[m] == 'np250'])):
            n = sum(1 for m in ids if truth[m] in keys)
            rows.append((name, len(ids), n, n / len(ids)))
        print(f'\n{label}')
        for name, tot, n, f in rows:
            print(f'  {name:10s} {n:4d} of {tot:4d} truths present ({f:.1%})')

    tally(a_keys_clean, 'Source A (GNPS rebuild) AFTER the NIST filter')
    tally(a_keys_nistonly, 'Source A: the 117 NIST-marked rows ONLY (what the filter removes)')
    tally(b_keys, 'Source B (MassBank harmonized), which has NO source_library column')
    tally(a_keys_clean | b_keys, 'A (filtered) + B together = what the overlay can actually match')


if __name__ == '__main__':
    main()

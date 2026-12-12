"""EXP102 E-6: Source B has no source_library column, so the pipeline's NIST guard skips it.
That is only safe if Source B carries no NIST-derived spectra under its OWN provenance columns.
This prints every distinct value of those columns, so the claim is checked rather than assumed.
"""
from pathlib import Path

import pandas as pd

B = Path(r'C:\casmi_data\datasets\samartalwar\casmi-2026-spectral-library-massbankharmonized\spectra.parquet')

d = pd.read_parquet(B, columns=['source', 'source_institution'])
for c in ('source', 'source_institution'):
    v = d[c].astype(str)
    nist = v.str.contains('nist', case=False, na=False)
    print(f'--- {c}: {v.nunique()} distinct | rows mentioning NIST: {int(nist.sum())}')
    for k, n in v.value_counts().head(25).items():
        print(f'    {n:7d}  {k[:90]}')

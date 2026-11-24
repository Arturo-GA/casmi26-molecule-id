import pandas as pd, numpy as np, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(r'C:\Kaggle\CASMI 2026')
p = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
sch = pq.read_schema(p)
print(sch.names)
cols = [c for c in sch.names if c not in ('mzs', 'intensities')]
mb = pd.read_parquet(p, columns=cols)
X = pd.read_csv(Path(__file__).parent / 'ext_hidden.csv')
keys = set(X.key[X.reachB])
mb['k14'] = mb.inchikey.astype(str).str[:14]
hit = mb[mb.k14.isin(keys) & ~mb.is_casmi_subset.astype(bool)]
for c in cols:
    if hit[c].dtype == object and hit[c].nunique() < 40 and c not in ('smiles', 'inchikey'):
        print(c, hit[c].astype(str).value_counts().head(8).to_dict())
print('rows', len(hit), 'structures', hit.k14.nunique())

import pandas as pd, numpy as np, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(r'C:\Kaggle\CASMI 2026')
p = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
cols = ['spectrum_id','source','source_institution','inchikey','exact_mass','precursor_mz','adduct','ion_mode','instrument_type','is_casmi_subset']
mb = pd.read_parquet(p, columns=cols)
X = pd.read_csv(Path(__file__).parent / 'ext_hidden.csv')
keys = set(X.key[X.reachB])
mb['k14'] = mb.inchikey.astype(str).str[:14]
hit = mb[mb.k14.isin(keys) & ~mb.is_casmi_subset.astype(bool)]
for c in ('source','source_institution','instrument_type','adduct','ion_mode'):
    print(c, hit[c].astype(str).value_counts().head(8).to_dict())
print('rows', len(hit), 'structures', hit.k14.nunique())

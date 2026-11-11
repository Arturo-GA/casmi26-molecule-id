import pandas as pd, re, sys
from pathlib import Path
W = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K06')
ids = pd.read_parquet(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet')
tr = ids[ids.formula == 'C13H16N2O3']
txt = (W/'catalog_C13H16N2O3.txt').read_text(encoding='utf-8', errors='replace')
keys = set(re.findall(r'clave ([A-Z]{14})', txt))
print('catalog keys', len(keys), 'train identities with formula', len(tr))
tr = tr.assign(in_cat=tr.inchikey14.isin(keys))
print(tr.in_cat.value_counts())
for _, r in tr.iterrows():
    print(r.inchikey14, r.in_cat, r.smiles)

import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
m = pd.read_parquet(sys.argv[1])
print(m.columns.tolist()); print(len(m))
for c in ['source_library', 'ionization_mode', 'adduct', 'instrument_type']:
    if c in m.columns:
        print(c, m[c].astype(str).value_counts().head(15).to_dict())
k = 'inchikey14' if 'inchikey14' in m.columns else None
if k: print('unique ik14', m[k].nunique())

import pandas as pd, numpy as np, pyarrow.parquet as pq
ROOT = r'C:\Kaggle\CASMI 2026'
cols = ['ingest_lib','inchikey14','normalized_smiles','molecular_formula','adduct','ionization_mode','precursor_mz','instrument_type']
df = pq.read_table(ROOT + r'\data\train.parquet', columns=cols, filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas()
print(len(df), df.inchikey14.nunique())
print(df.adduct.value_counts().to_dict())
print(df.ionization_mode.value_counts(dropna=False).to_dict())
print(df.instrument_type.value_counts(dropna=False).to_dict())
# adduct polarity consistency
df['sfx'] = df.adduct.str[-1]
print(pd.crosstab(df.sfx, df.ionization_mode))
# smiles per key
print('smiles per key max', df.groupby('inchikey14').normalized_smiles.nunique().max())
print('formula per key max', df.groupby('inchikey14').molecular_formula.nunique().max())
te = pd.read_parquet(ROOT + r'\data\test.parquet')
print(te.columns.tolist())
print(te.adduct.value_counts().to_dict())
print(te.ionization_mode.value_counts().to_dict())
s = te.groupby('molecule_id').size()
print('visible spectra/molecule', s.describe().to_dict(), s.value_counts().sort_index().to_dict())
e = pq.read_table(ROOT + r'\data\train.parquet', columns=['ingest_lib','adduct'], filters=[('ingest_lib','=','enveda-180')]).to_pandas()
print('e180 adducts', e.adduct.value_counts().to_dict())

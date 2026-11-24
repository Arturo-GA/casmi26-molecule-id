import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds

TRAIN = r'C:\Kaggle\CASMI 2026\data\train.parquet'
OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'

cols = ['ingest_lib', 'normalized_smiles', 'inchikey', 'inchikey14', 'molecular_formula', 'ionization_mode',
        'instrument_type', 'adduct', 'adduct_orig', 'precursor_mz', 'precursor_error_ppm', 'ms2_mzs',
        'ms2_normalized_intensities', 'num_peaks', 'collision_energy_ev']
d = ds.dataset(TRAIN, format='parquet')
t = d.to_table(columns=cols, filter=ds.field('ingest_lib') == 'enveda-np-examples')
df = t.to_pandas()
print('rows', len(df))
# keep the file order: dataset scanning preserves fragment/row-group order (single file)
df.to_pickle(OUT + r'\np_rows.pkl')
print(df.adduct.value_counts())
print(df.ionization_mode.value_counts())
print(pd.crosstab(df.adduct, df.ionization_mode))
print('unique inchikey14', df.inchikey14.nunique(), 'unique smiles', df.normalized_smiles.nunique(),
      'unique inchikey', df.inchikey.nunique())
g = df.groupby('inchikey14').normalized_smiles.nunique()
print('ik14 with >1 smiles', (g > 1).sum())
g2 = df.groupby('normalized_smiles').inchikey14.nunique()
print('smiles with >1 ik14', (g2 > 1).sum())
print(df.instrument_type.value_counts())
print(df[['precursor_mz', 'precursor_error_ppm', 'num_peaks']].describe())

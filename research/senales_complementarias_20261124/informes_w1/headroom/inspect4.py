import pandas as pd, numpy as np
D = r'C:/Kaggle/CASMI 2026/research/external/'
l = pd.read_parquet(D + 'np_knowledge_table/lotus_structure_genus.parquet')
print(l.shape); print(l.dtypes.to_string()); print(l.head(3).T.to_string()[:2000])
a = np.load(D + 'pubchem_popularity_prior/pc_ik14.npy', mmap_mode='r')
print(a.shape, a.dtype, a[:3])

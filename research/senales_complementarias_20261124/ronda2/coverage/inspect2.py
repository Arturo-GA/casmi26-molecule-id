import numpy as np, pyarrow.parquet as pq
a = np.load(r"C:/Kaggle/CASMI 2026/research/external/pubchem_popularity_prior/pc_ik14.npy", mmap_mode='r')
print('pc_ik14', a.dtype, a.shape, a[:3])
f = r"C:/Kaggle/CASMI 2026/experiments/exactmass_prod_20261121/results/union_norm_info.parquet"
t = pq.ParquetFile(f); print(f, t.metadata.num_rows, t.schema_arrow.names)
print(pq.read_table(f).slice(0,3).to_pandas())

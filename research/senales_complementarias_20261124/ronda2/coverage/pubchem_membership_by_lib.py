"""Share of train identities (InChIKey first block) present in the local PubChem tier (pc_ik14.npy, 105.9 M rows) and
in the public candidate pool (pool_popularity.csv), by ingest library. Read-only, CPU.
Membership uses the first 8 bytes of the 14-char key (false-positive rate ~1e-3 per query, negligible here)."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r"C:/Kaggle/CASMI 2026/"
t = pq.read_table(ROOT + "data/train.parquet", columns=['inchikey14', 'ingest_lib', 'instrument_type']).to_pandas()
ids = t.drop_duplicates(['inchikey14', 'ingest_lib'])
pc = np.load(ROOT + "research/external/pubchem_popularity_prior/pc_ik14.npy", mmap_mode='r')
pc8 = np.ascontiguousarray(np.frombuffer(pc, dtype=np.uint8).reshape(-1, 14)[:, :8]).view('<u8').ravel()
pc8.sort()
for extra in ("data/external/pubchem_membership_20261116/delta_pc_ik14.npy",):
    try:
        d = np.load(ROOT + extra)
        d8 = np.ascontiguousarray(np.frombuffer(d.astype('S14').tobytes(), dtype=np.uint8).reshape(-1, 14)[:, :8]).view('<u8').ravel()
        pc8 = np.sort(np.concatenate([pc8, d8]))
        print('added supplement', extra, len(d8))
    except Exception as e:
        print('supplement not added', extra, e)
pool = set(pd.read_csv(ROOT + "research/external/pubchem_popularity_prior/pool_popularity.csv", usecols=['inchikey14']).inchikey14.astype(str))


def in_pc(keys):
    b = np.array([k.encode().ljust(14, b'\0')[:14] for k in keys], dtype='S14')
    q = np.ascontiguousarray(np.frombuffer(b.tobytes(), dtype=np.uint8).reshape(-1, 14)[:, :8]).view('<u8').ravel()
    pos = np.clip(np.searchsorted(pc8, q), 0, len(pc8) - 1)
    return pc8[pos] == q


ids = ids.assign(in_pc=in_pc(list(ids.inchikey14.astype(str))), in_pool=ids.inchikey14.astype(str).isin(pool))
g = ids.groupby('ingest_lib').agg(n=('inchikey14', 'size'), in_pubchem=('in_pc', 'mean'), in_pool=('in_pool', 'mean'))
g['in_neither'] = ids.assign(nn=~(ids.in_pc | ids.in_pool)).groupby('ingest_lib').nn.mean()
print(g.sort_values('n', ascending=False).round(3).to_string())
all_ids = ids.drop_duplicates('inchikey14')
print('\nall train identities', len(all_ids), 'in PubChem', round(all_ids.in_pc.mean(), 3), 'in pool', round(all_ids.in_pool.mean(), 3))

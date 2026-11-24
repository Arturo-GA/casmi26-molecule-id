"""Scan the local PubChem tier key array (read-only) for truth and candidate keys -> documentation/src_mask."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
P = Path(r'C:/Kaggle/CASMI 2026/research/external/pubchem_popularity_prior')
M = pd.read_parquet(OUT / 'mols.parquet')
C = pd.read_parquet(OUT / 'cands.parquet')
keys = set(M.key) | set(M.plain_key) | set(C.plain_key.dropna()) | set(C.metric_key.dropna())
wanted = np.array(sorted(k.encode() for k in keys if k and len(k) == 14), dtype='S14')
print('wanted', len(wanted), flush=True)
arr = np.load(P / 'pc_ik14.npy', mmap_mode='r')
ls = np.load(P / 'pc_lsid.npy', mmap_mode='r')
lp = np.load(P / 'pc_lpmid.npy', mmap_mode='r')
sm = np.load(P / 'pc_src_mask.npy', mmap_mode='r')
t0 = time.time()
info = {}
for start in range(0, len(arr), 2_000_000):
    chunk = np.asarray(arr[start:start + 2_000_000])
    pos = np.searchsorted(wanted, chunk)
    ok = pos < len(wanted)
    ix = np.flatnonzero(ok)
    ix = ix[wanted[pos[ix]] == chunk[ix]]
    for j in ix:
        idx = start + int(j)
        k = chunk[j].decode()
        v = (float(ls[idx]) + float(lp[idx]), int(sm[idx]))
        if k in info:
            o = info[k]
            info[k] = (max(o[0], v[0]), o[1] | v[1], o[2] + 1)
        else:
            info[k] = (v[0], v[1], 1)
    if start % 20_000_000 == 0:
        print(f'{start:,} {time.time() - t0:.1f}s found {len(info)}', flush=True)
df = pd.DataFrame([(k, *v) for k, v in info.items()], columns=['key', 'tier_pop', 'tier_src', 'tier_rows'])
df.to_parquet(OUT / 'tier_info.parquet', index=False)
print('saved', df.shape, f'{time.time() - t0:.1f}s')

"""S3a: structural features for the V589 candidate pool (710k PubChem/COCONUT/train structures).

Reuses the featuriser of s1a. Output: results/pool_meta.parquet, results/pool_fp.npy, results/pool_desc.npy
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1a_featurize as F  # noqa: E402

ROOT = HERE.parents[1]
OUT = HERE / 'results'


def main():
    t0 = time.time()
    pool = pd.read_parquet(ROOT / '.cache/r79_v589_core_v1/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'mass'])
    have = set(pd.read_parquet(OUT / 'struct_meta.parquet', columns=['inchikey14']).inchikey14)
    pool = pool[~pool.key.isin(have)].drop_duplicates('key').reset_index(drop=True)
    print('pool-only structures', len(pool), flush=True)
    with Pool(10, initializer=F._init) as p:
        res = p.map(F.feat, pool.smiles.tolist(), chunksize=2000)
    ok = np.array([r is not None for r in res])
    pool = pool[ok].reset_index(drop=True)
    res = [r for r in res if r is not None]
    np.save(OUT / 'pool_fp.npy', np.stack([r[0] for r in res]))
    np.save(OUT / 'pool_desc.npy', np.stack([r[1] for r in res]))
    pool['scaffold'] = [r[2] for r in res]
    pool.to_parquet(OUT / 'pool_meta.parquet')
    print('done', len(pool), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

"""NP-likeness for every bench candidate with RDKit's Contrib NP_Score (Ertl et al. 2008), sigbench_20261202.

Why (3-dic, finding): pool_meta.np_likeness is populated only for COCONUT-sourced pool entries; train structures
(src 1, and every bench truth by construction) carry NaN. In the ISO view the truth is NaN in 100 % of queries
against 20 % (P), 51 % (F2) and 85 % (F1) of decoys, so a LightGBM base that receives np_likeness learns
"missing => truth" (a "NaN first" ranker alone gives P MRR 0.254). ISO+ was therefore leaky. This script computes
the same quantity for all candidates from the SMILES, with no missingness tied to the source.
Output: data/signals/np_rdkit.parquet (pid, np_rdkit).
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / 'data' / 'signals' / 'np_rdkit.parquet'
_MODEL = None


def _init():
    global _MODEL
    from rdkit import RDConfig, RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
    import npscorer
    _MODEL = (npscorer, npscorer.readNPModel())


def _score(smis):
    from rdkit import Chem
    npscorer, model = _MODEL
    out = np.full(len(smis), np.nan)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            try:
                out[i] = npscorer.scoreMol(m, model)
            except Exception:
                pass
    return out


def main():
    t = time.time()
    c = pd.read_parquet(HERE / 'data' / 'bench' / 'cands.parquet', columns=['pid', 'smiles'])
    u = c.drop_duplicates('pid').reset_index(drop=True)
    print(f'{len(c)} candidate rows, {len(u)} unique pids', flush=True)
    parts = np.array_split(u.smiles.values, 64)
    with Pool(6, initializer=_init) as pool:
        res = pool.map(_score, [list(p) for p in parts])
    u['np_rdkit'] = np.concatenate(res)
    u[['pid', 'np_rdkit']].to_parquet(OUT, index=False)
    print(f'done {time.time() - t:.0f}s, NaN {u.np_rdkit.isna().mean():.4f}, mean {u.np_rdkit.mean():.3f}', flush=True)


if __name__ == '__main__':
    main()

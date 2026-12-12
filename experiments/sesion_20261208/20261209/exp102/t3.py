"""EXP102 T-3 / P-1: how far the HSQC-Atlas plant natural products sit from our candidate pool.

(1) How many of the Atlas's 8.8k structures are absent from the 710.701-structure pool, by InChIKey14.
(2) For those absent, the Morgan-Tanimoto distance to the nearest pool neighbour, and whether they
    share a Bemis-Murcko scaffold with something in the pool - i.e. whether VT-style edits could reach them.
(3) Their mass coverage against the panel's precursor masses, which decides whether they are even
    insertable as tail candidates.
Read-only; prints a report. Atlas CSV is untrusted downloaded data, read as data only.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
ATLAS = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\hsqc_atlas\structures.csv')
POOL = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\research_wide\catalogue_inputs\casmi26-v2-pool\pool_meta.parquet')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(s)
    return (GEN.GetFingerprint(m), m) if m is not None else (None, None)


def main():
    a = pd.read_csv(ATLAS)
    pool = pd.read_parquet(POOL, columns=['key', 'smiles', 'mass'])
    a['k14'] = a.inchikey.astype(str).str[:14]
    pk = set(pool.key.astype(str))
    out = a[~a.k14.isin(pk)].drop_duplicates('k14')
    print(f'atlas rows {len(a)}  distinct keys {a.k14.nunique()}  pool {len(pool)}')
    print(f'ABSENT from pool: {len(out)}  ({100*len(out)/a.k14.nunique():.1f}% of the atlas)', flush=True)

    # Murcko scaffolds of the pool (sampled: full pool is 710k, scaffolds are the slow part)
    rng = np.random.default_rng(7)
    samp = pool.sample(min(80000, len(pool)), random_state=7)
    pool_fps, pool_scaf = [], set()
    for s in samp.smiles:
        f, m = fp(s)
        if f is None:
            continue
        pool_fps.append(f)
        try:
            pool_scaf.add(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)))
        except Exception:
            pass
    print(f'pool sample {len(pool_fps)} fps, {len(pool_scaf)} distinct Murcko scaffolds', flush=True)

    sims, shared, masses = [], 0, []
    from rdkit.Chem.Descriptors import ExactMolWt
    for s in out.smiles_final.astype(str):
        f, m = fp(s)
        if f is None:
            continue
        sims.append(max(DataStructs.BulkTanimotoSimilarity(f, pool_fps)))
        masses.append(ExactMolWt(m))
        try:
            if Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) in pool_scaf:
                shared += 1
        except Exception:
            pass
    sims = np.array(sims); masses = np.array(masses)
    print(f'\nnearest-pool-neighbour Tanimoto over {len(sims)} absent structures:')
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        print(f'  q{q:.2f} = {np.quantile(sims, q):.3f}')
    for t in (0.95, 0.9, 0.8, 0.7, 0.6, 0.4):
        print(f'  >= {t}: {int((sims >= t).sum())} ({100*(sims >= t).mean():.1f}%)')
    print(f'shares a Murcko scaffold with the pool sample: {shared} ({100*shared/len(sims):.1f}%)')
    print(f'\nmass of absent structures: median {np.median(masses):.1f}, '
          f'<700 Da {int((masses < 700).sum())}, 700-1159 Da {int(((masses >= 700) & (masses <= 1159)).sum())}')


if __name__ == '__main__':
    main()

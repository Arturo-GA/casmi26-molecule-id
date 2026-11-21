"""P0b: hybrid 4096-bit union fingerprints, so that training does not wait for the heavy tail of the pool.

p0_union_fp.py normalises all 715 048 structures but the last 75 000 pool structures (734-3365 Da) take about a
second each. This script writes, with incremental saving:
  - official normal form for every TRAIN structure (the training targets and every truth of the bench);
  - official normal form for the pool candidates of the natural-product panel gate (the candidates that p2_eval
    joins with the published identities), so the gate compares like with like;
  - parsed (un-normalised) form for the rest of the pool, used only as decoys and as E180 bench candidates.
Output: results/union_fp4096h_packed.npy [N,512] uint8, results/union_hybrid_info.parquet (ok, normal)
    .venv/Scripts/python.exe experiments/exactmass_prod_20261121/p0b_hybrid_fp.py [processes]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'

_te = _g4 = None


def _init():
    global _te, _g4
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    _te = rdMolStandardize.TautomerEnumerator()
    _g4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def _pack(mol):
    a = np.zeros(4096, dtype=np.uint8)
    a[list(_g4.GetFingerprint(mol).GetOnBits())] = 1
    return np.packbits(a)


def plain(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return None if m is None else _pack(m)


def normal(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        c = Chem.Mol(m)
        Chem.RemoveStereochemistry(c)
        c = _te.Canonicalize(c)
    except Exception:  # noqa: BLE001
        c = m
    return _pack(c)


def gate_candidates(sm, ukey):
    """union indices of the pool candidates that the panel gate uses (same join as p2_eval.py)."""
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c'])
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]]
    pairs = pairs.assign(molecule=sm.inchikey14.values[pairs.q.values], scorer_key=ukey[pairs.c.values])
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet', columns=['molecule', 'scorer_key']).drop_duplicates()
    j = pairs.merge(ids, on=['molecule', 'scorer_key'], how='inner')
    return np.unique(j.c.values)


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'smiles'])
    nT = len(sm)
    smiles = np.concatenate([sm.normalized_smiles.values, pm.smiles.values])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    n = len(smiles)
    gate = gate_candidates(sm, ukey)
    gate = gate[gate >= nT]
    print('train structures', nT, '| pool', n - nT, '| pool candidates of the panel gate', len(gate), flush=True)
    f4 = np.zeros((n, 512), np.uint8)
    ok = np.zeros(n, bool)
    is_normal = np.zeros(n, bool)
    with Pool(procs, initializer=_init) as pool:
        for i, r in enumerate(pool.imap(plain, smiles[nT:].tolist(), chunksize=2000)):
            if r is not None:
                f4[nT + i] = r
                ok[nT + i] = True
        print('pool parsed form done', f'{time.time() - t0:.0f}s', flush=True)
        todo = np.concatenate([gate, np.arange(nT)])            # gate candidates first: few and needed for the gate
        for k, r in enumerate(pool.imap(normal, smiles[todo].tolist(), chunksize=100)):
            i = todo[k]
            if r is not None:
                f4[i] = r
                ok[i] = True
                is_normal[i] = True
            if (k + 1) % 20000 == 0 or k + 1 == len(todo):
                print(f'normal form {k + 1}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    np.save(OUT / 'union_fp4096h_packed.npy', f4)
    pd.DataFrame({'ok': ok, 'normal': is_normal}).to_parquet(OUT / 'union_hybrid_info.parquet')
    print(f'done n={n} ok={ok.mean():.4f} normal: train {is_normal[:nT].mean():.4f} pool {int(is_normal[nT:].sum())} '
          f'wall={time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

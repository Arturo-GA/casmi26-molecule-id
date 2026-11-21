"""P0: fingerprints of every union structure (train structures + V589 pool) on the OFFICIAL metric normal form
(stereo removed, RDKit canonical tautomer), so that training targets, decoys and inference candidates share one
representation.

Input : ../col_signals_20261120/results/{struct_meta,pool_meta}.parquet  (union order = train rows, then pool rows)
Output: results/union_fp4096n_packed.npy  [N,512] uint8   Morgan r=2, 4096 bits, normalised form
        results/union_fp1024n_packed.npy  [N,128] uint8   Morgan r=2, 1024 bits, normalised form
        results/union_norm_info.parquet   ok, changed (raw FP != normalised FP), seconds
    .venv\\Scripts\\python.exe experiments\\exactmass_prod_20261121\\p0_union_fp.py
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
NPROC = 11

_te = _g4 = _g1 = None


def _init():
    global _te, _g4, _g1
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    _te = rdMolStandardize.TautomerEnumerator()
    _g4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g1 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def _bits(gen, mol, n):
    a = np.zeros(n, dtype=np.uint8)
    a[list(gen.GetFingerprint(mol).GetOnBits())] = 1
    return np.packbits(a)


def normal_form(mol):
    """Official metric normal form: stereo removed, then RDKit canonical tautomer."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return _te.Canonicalize(m)


def work(smi):
    from rdkit import Chem
    t0 = time.time()
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    raw = _bits(_g4, m, 4096)
    try:
        c = normal_form(m)
    except Exception:  # noqa: BLE001  (same exception policy as the metric: a failure keeps the parsed form)
        c = m
    f4 = _bits(_g4, c, 4096)
    return f4, _bits(_g1, c, 1024), bool((raw != f4).any()), time.time() - t0


def main():
    t0 = time.time()
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['normalized_smiles'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['smiles'])
    smiles = np.concatenate([sm.normalized_smiles.values, pm.smiles.values])
    n = len(smiles)
    if len(sys.argv) > 1:                      # smoke: first k of each block
        k = int(sys.argv[1])
        smiles = np.concatenate([sm.normalized_smiles.values[:k], pm.smiles.values[:k]])
        n = len(smiles)
    f4 = np.zeros((n, 512), np.uint8)
    f1 = np.zeros((n, 128), np.uint8)
    ok = np.zeros(n, bool)
    ch = np.zeros(n, bool)
    sec = np.zeros(n, np.float32)
    with Pool(NPROC, initializer=_init) as pool:
        for i, r in enumerate(pool.imap(work, smiles.tolist(), chunksize=200)):
            if r is not None:
                f4[i], f1[i], ch[i], sec[i] = r
                ok[i] = True
            if (i + 1) % 20000 == 0:
                el = time.time() - t0
                print(f'{i + 1}/{n} ok {ok[:i + 1].mean():.4f} changed {ch[:i + 1].mean():.4f} '
                      f'{el:.0f}s eta {el / (i + 1) * (n - i - 1):.0f}s', flush=True)
    tag = '' if len(sys.argv) == 1 else '_smoke'
    np.save(OUT / f'union_fp4096n_packed{tag}.npy', f4)
    np.save(OUT / f'union_fp1024n_packed{tag}.npy', f1)
    pd.DataFrame({'ok': ok, 'changed': ch, 'seconds': sec}).to_parquet(OUT / f'union_norm_info{tag}.parquet')
    nt = len(sm) if len(sys.argv) == 1 else int(sys.argv[1])
    print(f'done n={n} ok={ok.mean():.4f} changed train={ch[:nt].mean():.4f} pool={ch[nt:].mean():.4f} '
          f'cpu-seconds={sec.sum():.0f} max={sec.max():.1f}s wall={time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

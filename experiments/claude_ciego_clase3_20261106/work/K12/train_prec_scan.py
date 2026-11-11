"""List train spectra (analog index) with precursor m/z within tol of a value, showing identity, label and top peaks;
optionally require an ion. Read-only."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
target = float(sys.argv[1]); tol = float(sys.argv[2]); need = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else []
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}; inv_lib = {v: k for k, v in man['libs'].items()}
prec = np.asarray(np.load(IDX / 'prec.npy', mmap_mode='r'))
rows = np.flatnonzero(np.abs(prec - target) <= tol)
mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
ident = np.load(IDX / 'ident.npy', mmap_mode='r'); add = np.load(IDX / 'adduct.npy', mmap_mode='r'); lib = np.load(IDX / 'lib.npy', mmap_mode='r')
print(len(rows), 'spectra in window')
n = 0
for r in rows:
    pk = sorted([(float(a), float(b) ** 2) for a, b in zip(mz[r], w[r]) if a > 0], key=lambda t: -t[1])
    if not pk:
        continue
    mx = pk[0][1]
    if need and not all(any(abs(a - x) < 0.005 and b / mx >= 0.05 for a, b in pk) for x in need):
        continue
    i = int(ident[r]); n += 1
    print(f"{inv_lib.get(int(lib[r]))} {inv_add.get(int(add[r]))} p{float(prec[r]):.4f} {ids.formula[i]:<14} {ids.smiles[i]}")
    print('      ' + ' '.join(f'{a:.3f}:{b / mx:.2f}' for a, b in pk[:10]))
print(n, 'shown')

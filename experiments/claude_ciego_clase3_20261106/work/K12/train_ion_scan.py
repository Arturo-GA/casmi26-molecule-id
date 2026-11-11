"""Scan the train analog index (tools/analog_index) for spectra whose top-16 peaks contain given ions with a minimum
relative intensity; report the identities (to see which structures produce e.g. protonated EDC 156.1495)."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys, json, collections
from pathlib import Path
import numpy as np, pandas as pd
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ions = [float(x) for x in sys.argv[1].split(',')]
minrel = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
tol = 0.004
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}; inv_lib = {v: k for k, v in man['libs'].items()}
mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
ident = np.load(IDX / 'ident.npy', mmap_mode='r'); add = np.load(IDX / 'adduct.npy', mmap_mode='r')
prec = np.load(IDX / 'prec.npy', mmap_mode='r'); lib = np.load(IDX / 'lib.npy', mmap_mode='r')
hits = collections.defaultdict(list)
N = mz.shape[0]
for st in range(0, N, 200000):
    M = np.asarray(mz[st:st + 200000]); W = np.asarray(w[st:st + 200000], np.float32) ** 2
    W = W / np.maximum(W.max(axis=1, keepdims=True), 1e-12)
    ok = np.ones(len(M), bool)
    for ion in ions:
        hit = (np.abs(M - ion) <= tol) & (W >= minrel)
        ok &= hit.any(axis=1)
    for r in np.flatnonzero(ok):
        hits[int(ident[st + r])].append(st + r)
print(f'{len(hits)} identities with all ions {ions} at rel>={minrel}')
for i, rows in sorted(hits.items(), key=lambda kv: -len(kv[1]))[:40]:
    r = rows[0]
    pk = sorted([(float(a), float(b) ** 2) for a, b in zip(mz[r], w[r]) if a > 0], key=lambda t: -t[1])
    mx = pk[0][1]
    print(f"{len(rows):3d} sp  {inv_lib.get(int(lib[r]))} {inv_add.get(int(add[r]))} p{float(prec[r]):.3f}  {ids.formula[i]:<14} {ids.smiles[i]}")
    print('        ' + ' '.join(f'{a:.3f}:{b / mx:.2f}' for a, b in pk[:10]))

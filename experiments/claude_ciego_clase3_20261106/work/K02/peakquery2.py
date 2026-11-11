"""Espectros positivos de train (indice tools/analog_index) que contienen TODAS las m/z dadas (tol 0.005) en sus 16 picos."""
import os, sys, json, collections
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
tol = float(os.environ.get('TOL','0.005'))
req = [float(x) for x in sys.argv[1:]]
mode = np.load(D/'mode.npy', mmap_mode='r'); ident = np.load(D/'ident.npy', mmap_mode='r')
prec = np.load(D/'prec.npy', mmap_mode='r'); add = np.load(D/'adduct.npy', mmap_mode='r'); lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
ids = pd.read_parquet(D/'identities.parquet'); man = json.loads((D/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
N = len(mode); res = collections.defaultdict(list)
for st in range(0, N, 200000):
    sl = slice(st, min(N, st+200000))
    m = np.asarray(mz[sl], np.float32); ww = np.asarray(w[sl], np.float32)
    hit = np.asarray(mode[sl]) == 1
    for o in req:
        hit &= (np.abs(m - o) <= tol).any(axis=1)
    for j in np.flatnonzero(hit):
        i = st + j
        order = np.argsort(-ww[j])
        top = ' '.join(f'{m[j,k]:.3f}' for k in order[:6])
        res[int(ident[i])].append((float(prec[i]), inv_add.get(int(add[i]),'?'), inv_lib.get(int(lib[i]),'?'), top))
print(f'{req}: {len(res)} identidades, {sum(len(v) for v in res.values())} espectros')
rows = sorted(res.items(), key=lambda kv: -len(kv[1]))
for k, v in rows[:int(os.environ.get('SHOW','40'))]:
    r = ids.iloc[k]
    print(f'{len(v):3d} M={r.mono_mass:9.4f} {r.formula:<15} prec={v[0][0]:.3f} {v[0][1]:<10} {v[0][2]:<12} top[{v[0][3]}] {r.smiles}')

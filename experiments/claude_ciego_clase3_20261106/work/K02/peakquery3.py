"""Espectros positivos de train con todas las m/z requeridas y precursor en un rango; muestra top picos."""
import os, sys, json, collections
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
tol = float(os.environ.get('TOL','0.006'))
lo, hi = float(os.environ.get('PLO','0')), float(os.environ.get('PHI','5000'))
req = [float(x) for x in sys.argv[1:]]
mode = np.load(D/'mode.npy', mmap_mode='r'); ident = np.load(D/'ident.npy', mmap_mode='r')
prec = np.asarray(np.load(D/'prec.npy', mmap_mode='r')); add = np.load(D/'adduct.npy', mmap_mode='r'); lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
ids = pd.read_parquet(D/'identities.parquet'); man = json.loads((D/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
sel = np.flatnonzero((np.asarray(mode) == 1) & (prec >= lo) & (prec <= hi))
res = collections.defaultdict(list)
for st in range(0, len(sel), 200000):
    ix = sel[st:st+200000]
    m = np.asarray(mz[ix], np.float32); ww = np.asarray(w[ix], np.float32)
    hit = np.ones(len(ix), bool)
    for o in req:
        hit &= (np.abs(m - o) <= tol).any(axis=1)
    for j in np.flatnonzero(hit):
        i = ix[j]
        order = np.argsort(-ww[j])
        top = ' '.join(f'{m[j,k]:.3f}' for k in order[:8])
        res[int(ident[i])].append((float(prec[i]), inv_add.get(int(add[i]),'?'), inv_lib.get(int(lib[i]),'?'), top))
print(f'{req} prec {lo}-{hi}: {len(res)} identidades, {sum(len(v) for v in res.values())} espectros')
rows = sorted(res.items(), key=lambda kv: -len(kv[1]))
for k, v in rows[:int(os.environ.get('SHOW','40'))]:
    r = ids.iloc[k]
    print(f'{len(v):3d} {r.formula:<15} prec={v[0][0]:.3f} {v[0][1]:<10} {v[0][2]:<10} top[{v[0][3]}] {r.smiles}')

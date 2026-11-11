"""Consulta del indice de analogos (tools/analog_index, derivado de train): espectros positivos
cuyo pico mas intenso coincide con una m/z dada, opcionalmente con otros picos presentes."""
import os, sys, json, collections
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
base = float(sys.argv[1]); tol = 0.005
others = [float(x) for x in sys.argv[2:] if not x.startswith('--')]
rank_req = int(os.environ.get('RANK', '1'))   # base must be within top-RANK peaks
mode = np.load(D/'mode.npy', mmap_mode='r')
ident = np.load(D/'ident.npy', mmap_mode='r')
prec = np.load(D/'prec.npy', mmap_mode='r')
add = np.load(D/'adduct.npy', mmap_mode='r')
lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
N = len(mode); res = collections.defaultdict(list)
for st in range(0, N, 200000):
    sl = slice(st, min(N, st+200000))
    m = np.asarray(mz[sl], np.float32); ww = np.asarray(w[sl], np.float32)
    pos = np.asarray(mode[sl]) == 1
    order = np.argsort(-ww, axis=1)
    topm = np.take_along_axis(m, order[:, :rank_req], axis=1)
    hit = (np.abs(topm - base) <= tol).any(axis=1) & pos
    for o in others:
        hit &= (np.abs(m - o) <= tol).any(axis=1)
    for j in np.flatnonzero(hit):
        i = st + j
        res[int(ident[i])].append((float(prec[i]), inv_add.get(int(add[i]),'?'), inv_lib.get(int(lib[i]),'?')))
print(f'base {base} (top{rank_req}) + {others}: {len(res)} identidades, {sum(len(v) for v in res.values())} espectros')
rows = []
for k, v in res.items():
    r = ids.iloc[k]
    rows.append((len(v), r.mono_mass, r.formula, r.smiles, v[0]))
rows.sort(key=lambda x: (-x[0]))
for n, mm, f, s, v in rows[:int(os.environ.get('SHOW','60'))]:
    print(f'{n:4d} M={mm:9.4f} {f:<16} {v[1]:<10} {v[2]:<14} {s}')

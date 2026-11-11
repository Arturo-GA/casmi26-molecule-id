import sys, json, numpy as np, pandas as pd
from pathlib import Path
T = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(T / f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(T / 'identities.parquet')
man = json.loads((T / 'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
print('shapes', X['mz'].shape, X['w'].shape, X['prec'].shape, ids.shape, list(ids.columns))
mode = np.asarray(X['mode']); prec = np.asarray(X['prec'])
# args: list of required peaks "mz:minrelw" and optional neutral loss "L=245.126"
req = []; losses = []; pmin, pmax = 0, 1e9
for a in sys.argv[1:]:
    if a.startswith('P='):
        pmin, pmax = map(float, a[2:].split(':')); continue
    if a.startswith('L='):
        v = a[2:].split(":"); losses.append((float(v[0]), float(v[1]) if len(v) > 1 else 0.0))
    else:
        m, t = a.split(':'); req.append((float(m), float(t)))
tol = 0.005
N = X['mz'].shape[0]
keep = np.ones(N, bool) & (mode == 1) & (prec >= pmin) & (prec <= pmax)
for st in range(0, N, 400000):
    sl = slice(st, min(N, st+400000))
    mz = np.asarray(X['mz'][sl], np.float32); w = np.asarray(X['w'][sl], np.float32)
    wn = w / np.maximum(w.max(axis=1, keepdims=True), 1e-9)
    k = keep[sl].copy()
    for m, t in req:
        k &= ((np.abs(mz - m) <= tol) & (wn >= t)).any(axis=1)
    for L, lt in losses:
        p = prec[sl][:, None]
        k &= ((np.abs((p - mz) - L) <= 0.01) & (mz > 0) & (wn >= lt)).any(axis=1)
    keep[sl] = k
idx = np.flatnonzero(keep)
print('matches', len(idx))
seen = {}
for i in idx:
    ident = int(X['ident'][i])
    seen.setdefault(ident, []).append(i)
rows = []
for ident, ii in seen.items():
    r = ids.iloc[ident]
    i = ii[0]
    rows.append((r.formula, float(prec[i]), inv_add.get(int(X['adduct'][i]),'?'), inv_lib.get(int(X['lib'][i]),'?'), len(ii), r.smiles))
rows.sort(key=lambda x: x[1])
for row in rows[:200]:
    print(f"{row[0]:<16} prec {row[1]:.4f} {row[2]:<12} {row[3]:<12} n={row[4]:<3} {row[5]}")

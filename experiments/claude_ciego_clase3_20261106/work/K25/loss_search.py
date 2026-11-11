import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import json, sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(D/f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
losses = [float(t) for t in sys.argv[1].split(',')]
minrel = float(sys.argv[2])
tol = 0.006
mode = np.asarray(X['mode']); add = np.asarray(X['adduct'])
sel = np.flatnonzero((mode==1)&(add==0))
prec = np.asarray(X['prec'])
hits = {}
for st in range(0, len(sel), 200000):
    ix = sel[st:st+200000]
    mz = np.asarray(X['mz'][ix], np.float32); w = np.asarray(X['w'][ix], np.float32)
    rel = (w**2) / np.maximum((w**2).max(1, keepdims=True), 1e-9)
    p = prec[ix].astype(np.float32)
    ok = np.ones(len(ix), bool)
    for L in losses:
        m = (np.abs(mz - (p[:,None]-L)) <= tol) & (rel >= minrel)
        ok &= m.any(1)
    for j in np.flatnonzero(ok):
        i = int(X['ident'][ix[j]])
        o = np.argsort(-rel[j])
        pk = ' '.join(f"{mz[j][k]:.3f}:{rel[j][k]:.2f}" for k in o[:7] if rel[j][k]>0)
        hits.setdefault(i, (float(p[j]), inv_lib.get(int(X['lib'][ix[j]]),'?'), pk))
print(len(hits), 'identities')
for i,(pp,lib,pk) in list(hits.items())[:int(sys.argv[3]) if len(sys.argv)>3 else 80]:
    r = ids.iloc[i]
    print(f"{pp:.4f} {r.formula:<14} {lib:<11} {r.smiles:<60} | {pk}")

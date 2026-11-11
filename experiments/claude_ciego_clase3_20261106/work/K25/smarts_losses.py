import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import json, sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(D/f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
patt = Chem.MolFromSmarts(sys.argv[1])
losses = [float(t) for t in sys.argv[2].split(',')] if len(sys.argv)>2 and sys.argv[2] else []
frags = [float(t) for t in sys.argv[3].split(',')] if len(sys.argv)>3 and sys.argv[3] else []
maxmass = float(sys.argv[4]) if len(sys.argv)>4 else 400
cand = ids[ids.mono_mass < maxmass]
match = []
for i, s in zip(cand.index, cand.smiles):
    m = Chem.MolFromSmiles(s)
    if m is not None and m.HasSubstructMatch(patt):
        match.append(i)
match = set(match)
print(len(match), 'identities match', sys.argv[1])
ident = np.asarray(X['ident']); mode = np.asarray(X['mode']); add = np.asarray(X['adduct'])
rows = np.flatnonzero(np.isin(ident, list(match)) & (mode==1) & (add==0))
seen = {}
for r in rows:
    i = int(ident[r])
    mz = np.asarray(X['mz'][r], float); w = np.asarray(X['w'][r], float)
    if w.max() <= 0: continue
    rel = w**2 / (w**2).max()
    p = float(X['prec'][r])
    def val(t):
        k = np.abs(mz - t) <= 0.006
        return rel[k].max() if k.any() else 0.0
    lv = [val(p - L) for L in losses]
    fv = [val(f) for f in frags]
    o = np.argsort(-rel)
    pk = ' '.join(f"{mz[k]:.3f}:{rel[k]:.2f}" for k in o[:6] if rel[k] > 0)
    seen.setdefault(i, []).append((lv, fv, p, inv_lib.get(int(X['lib'][r]), '?'), pk))
for i, lst in list(seen.items())[:int(sys.argv[5]) if len(sys.argv)>5 else 60]:
    s = ids.loc[i, 'smiles']
    lv, fv, p, lib, pk = lst[0]
    print(f"{s:<55} n={len(lst)} prec {p:.3f} losses {['%.2f'%x for x in lv]} frags {['%.2f'%x for x in fv]} | {pk}")

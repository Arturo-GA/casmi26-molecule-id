import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
prec = np.load(d/'prec.npy'); mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); lib = np.load(d/'lib.npy'); ident = np.load(d/'ident.npy')
mz = np.load(d/'mz.npy'); w = np.load(d/'w.npy').astype(np.float32)
def peakw(target, tol=0.004):
    m = np.abs(mz - target) <= tol
    return np.where(m, w, 0).max(axis=1)
w134 = peakw(134.0964); w105 = peakw(105.0699); w117 = peakw(117.0699); w91 = peakw(91.0542)
sel = np.flatnonzero((mode == 1) & (w134**2 >= 0.03) & (w105**2 >= 0.03) & (prec < 400))
print('spectra with 134.096 & 105.070 >=0.03 (sq weight):', len(sel))
rows = {}
for r in sel:
    i = int(ident[r])
    sc = min(w134[r], w105[r])
    if i not in rows or sc > rows[i][0]:
        rows[i] = (sc, r)
out = sorted(rows.items(), key=lambda kv: -kv[1][0])
for i, (sc, r) in out[:80]:
    m = mz[r]; ww = w[r].astype(float)
    o = np.argsort(-ww); pk = ' '.join(f'{m[k]:.3f}:{ww[k]**2:.2f}' for k in o[:7] if m[k] > 0)
    print(f'{ids.iloc[i].smiles:45s} {ids.iloc[i].formula:12s} prec {prec[r]:.3f} {inv_add[int(add[r])]:10s} {inv_lib[int(lib[r])]:10s}| {pk}')

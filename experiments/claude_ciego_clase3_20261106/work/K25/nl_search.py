import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
prec = np.load(d/'prec.npy'); mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); lib = np.load(d/'lib.npy'); ident = np.load(d/'ident.npy')
mh = man['adducts']['[M+H]+']
sel = np.flatnonzero((mode == 1) & (add == mh))
mz = np.load(d/'mz.npy')[sel]; w = np.load(d/'w.npy')[sel].astype(np.float32)
# use theoretical [M+H]+ from identity mass instead of recorded precursor
P = (ids.mono_mass.to_numpy()[ident[sel]] + 1.007276).astype(np.float32)[:, None]
def lossw(nl, tol=0.006):
    m = np.abs((P - mz) - nl) <= tol
    return np.where(m & (mz > 0), w, 0).max(axis=1)
a = lossw(56.0262); b = lossw(85.0528); c = lossw(28.0313)
score = np.minimum(a, b)
ok = np.flatnonzero((a**2 >= 0.05) & (b**2 >= 0.05))
print('spectra with -C3H4O and -C4H7NO each >=0.05:', len(ok))
best = {}
for k in ok:
    i = int(ident[sel[k]])
    if i not in best or score[k] > score[best[i]]:
        best[i] = k
out = sorted(best.items(), key=lambda kv: -(w[kv[1]].astype(float)**2)[np.argmax(w[kv[1]])])
for i, k in sorted(best.items(), key=lambda kv: -score[kv[1]])[:60]:
    m = mz[k]; ww = w[k].astype(float); o = np.argsort(-ww)
    pk = ' '.join(f'{m[j]:.3f}:{ww[j]**2:.2f}' for j in o[:7] if m[j] > 0)
    print(f'{ids.iloc[i].smiles:50s} {ids.iloc[i].formula:12s} C3H4O {a[k]**2:.2f} C4H7NO {b[k]**2:.2f} C2H4 {c[k]**2:.2f} | {pk}')

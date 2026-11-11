import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
prec = np.load(d/'prec.npy'); mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); lib = np.load(d/'lib.npy'); ident = np.load(d/'ident.npy')
mz = np.load(d/'mz.npy', mmap_mode='r'); w = np.load(d/'w.npy', mmap_mode='r')
mh = man['adducts'].get('[M+H]+')
def show(rows, maxn=8):
    for r in rows[:maxn]:
        i = ident[r]; m = np.asarray(mz[r]); ww = np.asarray(w[r], float)
        o = np.argsort(-ww); pk = ' '.join(f'{m[k]:.4f}:{ww[k]**2:.2f}' for k in o if m[k] > 0)
        print(f'  prec {prec[r]:.4f} {inv_lib[int(lib[r])]} {inv_add[int(add[r])]} | {pk}')
# (a) same precursor
sel = np.flatnonzero((mode == 1) & (np.abs(prec - 190.1226) < 0.01))
print('spectra with precursor 190.1226+-0.01:', len(sel))
for i in np.unique(ident[sel]):
    r = sel[ident[sel] == i]
    print(ids.iloc[i].smiles, ids.iloc[i].formula, len(r), 'spectra')
    show(list(r), 4)

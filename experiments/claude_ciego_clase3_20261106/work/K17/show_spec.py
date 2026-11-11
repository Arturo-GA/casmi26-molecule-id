import sys, json
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.load(D / 'ident.npy', mmap_mode='r')
prec = np.load(D / 'prec.npy', mmap_mode='r')
add = np.load(D / 'adduct.npy', mmap_mode='r')
lib = np.load(D / 'lib.npy', mmap_mode='r')
mz = np.load(D / 'mz.npy', mmap_mode='r')
w = np.load(D / 'w.npy', mmap_mode='r')
targets = [int(x) for x in sys.argv[1:]]
identa = np.asarray(ident)
for t in targets:
    rows = np.flatnonzero(identa == t)
    r = ids.iloc[t]
    print('=== ident', t, r.formula, r.smiles, 'n spectra', len(rows))
    for row in rows[:12]:
        if inv_add.get(int(add[row])) != '[M+H]+':
            continue
        m = np.asarray(mz[row]); ww = np.asarray(w[row])
        ok = m > 0
        inten = ww[ok] ** 2; inten = inten / inten.max()
        order = np.argsort(-np.asarray(m[ok]))
        pk = ' '.join(f'{m[ok][j]:.4f}:{inten[j]:.2f}' for j in order)
        print(f'  row {row} {inv_lib.get(int(lib[row]))} prec {prec[row]:.4f}  {pk}')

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
targets = [l.strip() for l in open(sys.argv[1]) if l.strip()]
ident_arr = np.asarray(ident)
for smi in targets:
    rows = ids.index[ids.smiles == smi].tolist()
    if not rows:
        print('NOT FOUND', smi); continue
    for r in rows:
        pos = np.flatnonzero(ident_arr == r)
        print('====', ids.iloc[r].formula, smi, 'nspec', len(pos))
        for p in pos[:8]:
            m = np.asarray(mz[p]); ww = np.asarray(w[p])
            o = np.argsort(m); m = m[o]; ww = ww[o]
            keep = m > 0
            print(f"  {inv_lib.get(int(lib[p]),'?')} {inv_add.get(int(add[p]),'?')} prec {float(prec[p]):.4f}: " +
                  ' '.join(f"{a:.4f}:{b:.2f}" for a, b in zip(m[keep], ww[keep])))

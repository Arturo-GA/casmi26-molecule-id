import sys, json
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ident = np.load(D/'ident.npy', mmap_mode='r')
prec = np.load(D/'prec.npy', mmap_mode='r')
add = np.load(D/'adduct.npy', mmap_mode='r')
lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r')
w = np.load(D/'w.npy', mmap_mode='r')
print(ids.columns.tolist())
targets = sys.argv[1:]
ident_arr = np.asarray(ident)
for t in targets:
    sel = ids.index[ids.smiles == t].tolist()
    if not sel:
        print('NOT FOUND', t); continue
    for i in sel:
        r = ids.iloc[i]
        rows = np.flatnonzero(ident_arr == i)
        print('====', r.formula, r.smiles, 'nspec', len(rows))
        for row in rows[:12]:
            pk = sorted([(float(m), float(x)) for m, x in zip(mz[row], w[row]) if m > 0], key=lambda z: z[0])
            mx = max(x for _, x in pk) if pk else 1
            print('  prec %.4f %s %s | ' % (prec[row], inv_add.get(int(add[row]), '?'), inv_lib.get(int(lib[row]), '?')) +
                  ' '.join('%.4f:%.2f' % (m, (x/mx)**2) for m, x in pk))

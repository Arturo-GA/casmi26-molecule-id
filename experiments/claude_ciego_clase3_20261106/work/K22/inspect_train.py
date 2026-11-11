import sys, json
import numpy as np, pandas as pd
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((D/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(D/'identities.parquet')
print(ids.columns.tolist())
ident = np.load(D/'ident.npy', mmap_mode='r')
prec = np.load(D/'prec.npy', mmap_mode='r')
add = np.load(D/'adduct.npy', mmap_mode='r')
lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r')
w = np.load(D/'w.npy', mmap_mode='r')
mode = sys.argv[1]
if mode == 'keys':
    keys = sys.argv[2:]
    col = [c for c in ids.columns if 'key' in c.lower()][0]
    for k in keys:
        sel = np.flatnonzero(ids[col].astype(str).str.startswith(k).to_numpy())
        for i in sel:
            r = ids.iloc[i]
            rows = np.flatnonzero(np.asarray(ident) == i)
            print('==', k, r.smiles, r.formula, 'nspec', len(rows))
            for row in rows[:12]:
                m = np.asarray(mz[row]); ww = np.asarray(w[row])
                o = np.argsort(-ww)
                pk = ' '.join(f'{m[j]:.4f}:{ww[j]**2/ (ww.max()**2):.3f}' for j in o if m[j] > 0)
                print('  ', inv_lib.get(int(lib[row])), inv_add.get(int(add[row])), f'{prec[row]:.4f}', pk)
elif mode == 'prec':
    target = float(sys.argv[2]); tol = float(sys.argv[3]); addname = sys.argv[4] if len(sys.argv) > 4 else None
    p = np.asarray(prec)
    sel = np.flatnonzero(np.abs(p - target) <= tol)
    if addname:
        code = man['adducts'][addname]
        sel = sel[np.asarray(add)[sel] == code]
    print('n', len(sel))
    seen = {}
    for row in sel:
        i = int(ident[row]); r = ids.iloc[i]
        seen.setdefault(i, []).append(row)
    for i, rows in seen.items():
        r = ids.iloc[i]
        print('==', r.smiles, r.formula, 'nspec', len(rows))
        for row in rows[:4]:
            m = np.asarray(mz[row]); ww = np.asarray(w[row])
            o = np.argsort(-ww)
            pk = ' '.join(f'{m[j]:.4f}:{ww[j]**2/(ww.max()**2):.3f}' for j in o[:10] if m[j] > 0)
            print('  ', inv_lib.get(int(lib[row])), inv_add.get(int(add[row])), f'{prec[row]:.4f}', pk)

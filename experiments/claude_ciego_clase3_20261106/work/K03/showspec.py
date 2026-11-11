import sys, json, numpy as np, pandas as pd
from pathlib import Path
T = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(T / f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(T / 'identities.parquet')
man = json.loads((T / 'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
ident = np.asarray(X['ident'])
for smi in sys.argv[1:]:
    hits = ids.index[ids.smiles == smi].tolist()
    for h in hits:
        rows = np.flatnonzero(ident == h)
        print('==', smi, ids.loc[h, 'formula'], 'nspec', len(rows))
        for r in rows[:6]:
            mz = np.asarray(X['mz'][r]); w = np.asarray(X['w'][r], float)
            o = np.argsort(-w); wn = w / w.max()
            pk = ' '.join(f'{mz[i]:.4f}:{wn[i]:.2f}' for i in o if mz[i] > 0)
            print(f"  prec {X['prec'][r]:.4f} {inv_add.get(int(X['adduct'][r]))} {inv_lib.get(int(X['lib'][r]))} | {pk}")

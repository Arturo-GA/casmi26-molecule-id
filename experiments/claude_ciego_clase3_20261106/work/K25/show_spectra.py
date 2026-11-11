import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import json, sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
X = {n: np.load(D/f'{n}.npy', mmap_mode='r') for n in ('prec','mode','adduct','lib','ident','mz','w')}
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
inv_add = {v:k for k,v in man['adducts'].items()}
print(ids.columns.tolist())
keycol = [c for c in ids.columns if 'inchikey' in c.lower()][0]
def k14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m else None
ident = np.asarray(X['ident'])
for s in sys.argv[1:]:
    k = k14(s)
    hit = np.flatnonzero(ids[keycol].to_numpy()==k)
    print('====', s, k, 'found' if len(hit) else 'NOT in train')
    for h in hit:
        rows = np.flatnonzero(ident==h)
        for r in rows[:12]:
            mz = np.asarray(X['mz'][r]); w = np.asarray(X['w'][r], float)
            o = np.argsort(-w); 
            pk = ' '.join(f"{mz[i]:.4f}:{w[i]**2/ (w.max()**2):.2f}" for i in o if w[i]>0)
            print(f"  {inv_lib.get(int(X['lib'][r]))} {inv_add.get(int(X['adduct'][r]))} prec {float(X['prec'][r]):.4f} | {pk}")

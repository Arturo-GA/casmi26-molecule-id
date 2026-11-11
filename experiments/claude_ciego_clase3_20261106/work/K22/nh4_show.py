import numpy as np, json, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D=Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
man=json.loads((D/'manifest.json').read_text())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ids=pd.read_parquet(D/'identities.parquet')
ident=np.load(D/'ident.npy'); add=np.load(D/'adduct.npy'); lib=np.load(D/'lib.npy'); prec=np.load(D/'prec.npy')
mz=np.load(D/'mz.npy', mmap_mode='r'); w=np.load(D/'w.npy', mmap_mode='r')
q=Chem.MolFromSmarts('[#6][CX3](=O)[NX3H1][CX4H1]([CH2]c1ccccc1)C(=O)[OH]')
hit=[i for i,s in enumerate(ids.smiles.tolist()) if 'C(=O)O' in s and (m:=Chem.MolFromSmiles(s)) is not None and m.HasSubstructMatch(q)]
code=man['adducts']['[M+NH4]+']
rows=np.flatnonzero(np.isin(ident,hit) & (add==code))
for row in rows[:20]:
    r=ids.iloc[int(ident[row])]
    m=np.asarray(mz[row]); ww=np.asarray(w[row]); o=np.argsort(-ww)
    print(inv_lib[int(lib[row])], f'{prec[row]:.4f}', r.smiles, r.formula)
    print('    ', ' '.join(f'{m[j]:.4f}:{ww[j]**2/(ww.max()**2):.3f}' for j in o[:10] if m[j]>0))

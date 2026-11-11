import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
prec = np.load(d/'prec.npy'); mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); lib = np.load(d/'lib.npy'); ident = np.load(d/'ident.npy')
mz = np.load(d/'mz.npy', mmap_mode='r'); w = np.load(d/'w.npy', mmap_mode='r')
mh = man['adducts']['[M+H]+']
pats = {k: Chem.MolFromSmarts(v) for k, v in {
 'Nalkyl_pyrrolidinone_unsub': '[CH2;R1]1[CH2;R1][CH2;R1]N([CX4;!R])C1=O',
 'Naryl_pyrrolidinone_unsub': '[CH2;R1]1[CH2;R1][CH2;R1]N(c)C1=O',
 'propanoyl_tert_amide_aliph': '[CH3][CH2]C(=O)N([CX4])[CX4]',
 'THIQ_Nacyl': 'O=C[N;R]1[CH2]c2ccccc2[CH2][CH2]1',
 'azetidine_Nacyl': 'O=CN1CCC1',
}.items()}
small = ids[(ids.mono_mass < 260)]
hits = {k: [] for k in pats}
for i, smi in zip(small.index, small.smiles):
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    for k, p in pats.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
pos = {}
sel_rows = np.flatnonzero((mode == 1) & (add == mh))
row_by_ident = pd.Series(sel_rows).groupby(ident[sel_rows]).apply(list).to_dict()
for k, lst in hits.items():
    print('=====', k, len(lst))
    for i in lst[:25]:
        rows = row_by_ident.get(i, [])
        if not rows: continue
        mm = ids.iloc[i].mono_mass + 1.007276
        print(ids.iloc[i].smiles, ids.iloc[i].formula, f'[M+H] {mm:.4f}', len(rows), 'sp')
        for r in rows[:2]:
            m = np.asarray(mz[r]); ww = np.asarray(w[r], float); o = np.argsort(-ww)
            pk = ' '.join(f'{m[j]:.3f}({mm-m[j]:.3f}):{ww[j]**2:.2f}' for j in o[:8] if m[j] > 0)
            print('    ', inv_lib[int(lib[r])], pk)

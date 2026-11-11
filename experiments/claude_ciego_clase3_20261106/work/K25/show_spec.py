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
key2i = dict(zip(ids.inchikey14, ids.index))
mode_arg = sys.argv[1]
qs = sys.argv[2:]
if mode_arg == 'smarts':
    pats = [Chem.MolFromSmarts(q) for q in qs]
    small = ids[ids.mono_mass < float(300)]
    targets = []
    for i, smi in zip(small.index, small.smiles):
        m = Chem.MolFromSmiles(smi)
        if m is not None and any(m.HasSubstructMatch(p) for p in pats):
            targets.append(i)
else:
    targets = []
    for s in qs:
        k = Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
        if k in key2i: targets.append(key2i[k])
        else: print('not in train:', s)
rows_all = np.flatnonzero(np.isin(ident, np.array(targets)))
for i in targets:
    rows = rows_all[ident[rows_all] == i]
    rows = [r for r in rows if mode[r] == 1]
    mm = ids.iloc[i].mono_mass + 1.007276
    print(f'## {ids.iloc[i].smiles} {ids.iloc[i].formula} [M+H] {mm:.4f} n={len(rows)}')
    for r in rows[:4]:
        m = np.asarray(mz[r]); ww = np.asarray(w[r], float); o = np.argsort(-ww)
        pk = ' '.join(f'{m[j]:.3f}:{ww[j]**2:.2f}' for j in o[:12] if m[j] > 0)
        print(f'   {inv_lib[int(lib[r])]:10s} {inv_add[int(add[r])]:8s} {prec[r]:.3f} | {pk}')

import sys, json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
ids = pd.read_parquet(d/'identities.parquet')
man = json.loads((d/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ident = np.load(d/'ident.npy', mmap_mode='r'); prec=np.load(d/'prec.npy', mmap_mode='r')
mz = np.load(d/'mz.npy', mmap_mode='r'); w=np.load(d/'w.npy', mmap_mode='r')
add = np.load(d/'adduct.npy', mmap_mode='r'); lib=np.load(d/'lib.npy', mmap_mode='r')
q = Chem.MolFromSmiles(sys.argv[1]) or Chem.MolFromSmarts(sys.argv[1])
lo, hi = float(sys.argv[2]), float(sys.argv[3])
sel=[]
mono = ids.mono_mass.to_numpy()
cand = np.flatnonzero((mono>=lo)&(mono<=hi))
for i in cand:
    m = Chem.MolFromSmiles(ids.iloc[i].smiles)
    if m is not None and m.HasSubstructMatch(q):
        sel.append(i)
print('identities', len(sel))
identarr = np.asarray(ident)
for i in sel:
    rows = np.flatnonzero(identarr==i)
    print('\n#', i, ids.iloc[i].formula, round(mono[i],4), ids.iloc[i].smiles, 'nspec', len(rows))
    for r in rows[:6]:
        pk = [(float(a),float(b)) for a,b in zip(mz[r],w[r]) if a>0]
        pk.sort(key=lambda x:-x[1])
        print('  ', inv_lib.get(int(lib[r])), inv_add.get(int(add[r])), 'prec', round(float(prec[r]),4), ' '.join(f'{a:.4f}:{b:.2f}' for a,b in pk[:14]))

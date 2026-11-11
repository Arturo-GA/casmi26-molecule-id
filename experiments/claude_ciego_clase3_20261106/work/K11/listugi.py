import sys, json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
ids = pd.read_parquet(d / 'identities.parquet')
man = json.loads((d / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
inv_add = {v: k for k, v in man['adducts'].items()}
ident = np.asarray(np.load(d / 'ident.npy', mmap_mode='r'))
lib = np.asarray(np.load(d / 'lib.npy', mmap_mode='r'))
add = np.asarray(np.load(d / 'adduct.npy', mmap_mode='r'))
q = Chem.MolFromSmarts(sys.argv[1])
lo, hi = float(sys.argv[2]), float(sys.argv[3])
mono = ids.mono_mass.to_numpy()
cand = np.flatnonzero((mono >= lo) & (mono <= hi))
n = 0
for i in cand:
    m = Chem.MolFromSmiles(ids.iloc[i].smiles)
    if m is None or not m.HasSubstructMatch(q):
        continue
    rows = np.flatnonzero(ident == i)
    libs = sorted(set(inv_lib.get(int(lib[r])) for r in rows))
    adds = sorted(set(inv_add.get(int(add[r])) for r in rows))
    print(ids.iloc[i].formula, round(mono[i], 3), libs, adds, ids.iloc[i].smiles)
    n += 1
print('n', n)

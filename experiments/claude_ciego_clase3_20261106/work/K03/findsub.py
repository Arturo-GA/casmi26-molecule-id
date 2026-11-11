import sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(T / 'identities.parquet')
patt = Chem.MolFromSmarts(sys.argv[1])
mmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0
mmax = float(sys.argv[3]) if len(sys.argv) > 3 else 5000
sub = ids[(ids.mono_mass >= mmin) & (ids.mono_mass <= mmax)]
out = []
for i, r in sub.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is not None and m.HasSubstructMatch(patt):
        out.append((r.mono_mass, r.formula, r.smiles))
out.sort()
print(len(out))
for o in out[:300]:
    print(f"{o[0]:.4f} {o[1]:<16} {o[2]}")

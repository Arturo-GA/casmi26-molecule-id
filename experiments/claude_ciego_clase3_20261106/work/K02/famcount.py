"""Cuenta identidades de train (tools/analog_index/identities.parquet) por SMARTS y rango de masa; lista formulas cercanas a una masa."""
import os, sys
import pandas as pd
from pathlib import Path
from rdkit import Chem
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
patt = Chem.MolFromSmarts(sys.argv[1])
mlo, mhi = float(os.environ.get('MLO','0')), float(os.environ.get('MHI','5000'))
sub = ids[(ids.mono_mass >= mlo) & (ids.mono_mass <= mhi)]
hits = []
for r in sub.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is not None and m.HasSubstructMatch(patt):
        hits.append((r.mono_mass, r.formula, r.smiles))
print(len(hits), 'identidades')
for h in sorted(hits)[:int(os.environ.get('SHOW','60'))]:
    print(f'{h[0]:9.4f} {h[1]:<15} {h[2]}')

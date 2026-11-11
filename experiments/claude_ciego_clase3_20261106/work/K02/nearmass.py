"""Identidades de train (tools/analog_index/identities.parquet) con esqueleto de acido biliar (SMARTS) y masa en ventana."""
import os, sys
import pandas as pd
from pathlib import Path
from rdkit import Chem
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
patt = Chem.MolFromSmarts(sys.argv[1])
m0, win = float(sys.argv[2]), float(sys.argv[3])
sub = ids[(ids.mono_mass - m0).abs() <= win]
n = 0
for r in sub.sort_values('mono_mass').itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is not None and m.HasSubstructMatch(patt):
        n += 1
        print(f'{r.mono_mass:9.4f} {r.mono_mass - m0:+8.4f} {r.formula:<15} {r.smiles}')
print(n, 'identidades')

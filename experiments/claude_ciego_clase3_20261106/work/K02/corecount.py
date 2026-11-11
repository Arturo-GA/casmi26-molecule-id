"""Cuenta nucleos trihidroxilados (3,7,12 vs 3,6,7) entre identidades de train con cadena lateral C24 conjugada."""
import pandas as pd
from pathlib import Path
from rdkit import Chem
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
pats = {
 'colico_3_7_12': "CC(CCC(=O)[!#1])C1CCC2C3C([OX2])CC4CC([OX2])CCC4(C)C3CC([OX2])C12C",
 'muricolico_3_6_7': "CC(CCC(=O)[!#1])C1CCC2C3C([OX2])C([OX2])C4CC([OX2])CCC4(C)C3CCC12C",
 'dihidroxi_3_7': "CC(CCC(=O)[!#1])C1CCC2C3C([OX2])CC4CC([OX2])CCC4(C)C3CCC12C",
 'dihidroxi_3_12': "CC(CCC(=O)[!#1])C1CCC2C3CCC4CC([OX2])CCC4(C)C3CC([OX2])C12C",
}
pp = {k: Chem.MolFromSmarts(v) for k, v in pats.items()}
cnt = {k: 0 for k in pats}
sub = ids[(ids.mono_mass > 380) & (ids.mono_mass < 1000)]
for s in sub.smiles:
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for k, p in pp.items():
        if m.HasSubstructMatch(p): cnt[k] += 1
print(cnt)

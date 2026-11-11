import sys, json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
pats = {
 'hydroxyindole_ethylN': Chem.MolFromSmarts('[OX2H]c1ccc2[nH]cc(CC[NX3])c2c1'),
 'any_OH_indol3ylethylN': Chem.MolFromSmarts('[OX2H]c1cccc2[nH]cc(CC[NX3])c12'),
 'lactoyl_amide': Chem.MolFromSmarts('[CH3][CH1]([OH1])C(=O)[NX3;H1]'),
 'hydroxypropanoyl_amide': Chem.MolFromSmarts('[OH1][CH2][CH2]C(=O)[NX3;H1]'),
}
which = sys.argv[1]
p = pats[which]
hits = []
for i, r in ids.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None: continue
    if m.HasSubstructMatch(p):
        hits.append((i, r.inchikey14, r.formula, round(r.mono_mass, 4), r.smiles))
print(which, len(hits))
for h in hits[:300]:
    print(*h)

import sys, json, pickle
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
pats = {
 'trypt_any': Chem.MolFromSmarts('c1ccc2[nH]cc(CC[NX3])c2c1'),
 'sero5': Chem.MolFromSmarts('[OX2H]c1ccc2[nH]cc(CC[NX3])c2c1'),
 'lactoyl_amide': Chem.MolFromSmarts('[CH3][CH1]([OH1])C(=O)[NX3;H1]'),
 'hpropanoyl_amide': Chem.MolFromSmarts('[OH1][CH2][CH2]C(=O)[NX3;H1]'),
 'ethylcarbamate': Chem.MolFromSmarts('[CH3][CH2]OC(=O)[NX3;H1][CH2]'),
 'Nalkyl_ala': Chem.MolFromSmarts('[CH3][CH1]([NX3;H1][CH2][CH2]c)C(=O)[OH1]'),
}
out = {k: [] for k in pats}
for i, r in ids.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None: continue
    for k, p in pats.items():
        if m.HasSubstructMatch(p):
            out[k].append((i, r.inchikey14, r.formula, round(r.mono_mass, 4), r.smiles))
pickle.dump(out, open('sero_hits.pkl', 'wb'))
for k, v in out.items():
    print('==', k, len(v))
    for h in v[:80]:
        print(*h)

import json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
sub = ids[(ids.mono_mass > 380) & (ids.mono_mass < 700)]
core = Chem.MolFromSmarts('[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2')
pats = {
 'OAc_on_ring': Chem.MolFromSmarts('[CH3]C(=O)O[C;R]'),
 'sidechain_amide_AA': Chem.MolFromSmarts('[CH2;!R][CH2;!R]C(=O)N[CX4]C(=O)[OX2H1,OX1-]'),
 'ring_ester_AA': Chem.MolFromSmarts('[C;R]OC(=O)[CX4][NX3]'),
 'ring_ester_gammaGlu': Chem.MolFromSmarts('[C;R]OC(=O)CC[CX4]([NX3])C(=O)O'),
 'NAc': Chem.MolFromSmarts('[CH3]C(=O)[NX3][CX4]C(=O)O'),
 'ring_N_AA': Chem.MolFromSmarts('[C;R][NX3;!R][CX4;!R]C(=O)[OX2H1]'),
}
rows=[]
for i, r in sub.iterrows():
    if 'N' not in r.formula and 'O' not in r.formula: continue
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(core): continue
    flags = [k for k,p in pats.items() if m.HasSubstructMatch(p)]
    if not flags: continue
    rows.append((r.formula, ','.join(flags), r.smiles))
print(len(rows))
for f, fl, s in sorted(rows, key=lambda x: x[1]):
    print(f, fl, s)

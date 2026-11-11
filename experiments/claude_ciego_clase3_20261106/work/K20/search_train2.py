import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = pd.read_parquet(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet')
pats = {
 'BA_amide': Chem.MolFromSmarts('[CH3][CH]([CH2][CH2]C(=O)[#7])C1CCC2C3CCC4CCCCC4([CH3])C3CCC12[CH3]'),
 'BA_any_sidechainC24': Chem.MolFromSmarts('[CH3][CH]([CH2][CH2]C(=O))C1CCC2C3CCC4CCCCC4([CH3])C3CCC12[CH3]'),
 'DMAPA_amide': Chem.MolFromSmarts('[CX3](=O)[NX3][CH2][CH2][CH2][NX3;H0]([CH3])[CH3]'),
 'DMAPA_quat': Chem.MolFromSmarts('[CX3](=O)[NX3][CH2][CH2][CH2][NX4+]([CH3])[CH3]'),
 'NCH2CH2CONH2': Chem.MolFromSmarts('[#7][CH2][CH2]C(=O)[NH2]'),
}
hits = {k: [] for k in pats}
for i, (s, f, m) in enumerate(zip(d.smiles, d.formula, d.mono_mass)):
    if m < 300:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for k, p in pats.items():
        if mol.HasSubstructMatch(p):
            hits[k].append((round(m, 4), f, s))
for k, v in hits.items():
    print('==', k, len(v))
    if k == 'BA_any_sidechainC24':
        continue
    for x in sorted(v)[:300]:
        print('  ', x)

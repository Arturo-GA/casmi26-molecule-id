import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
ids = pd.read_parquet(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet")
print(ids.columns.tolist(), len(ids))
sub = ids[(ids.mono_mass > 400) & (ids.mono_mass < 800)]
# steroid ABCD core generic
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
# amine N (not amide) attached to ring carbon
amineN = Chem.MolFromSmarts('[CR1,CR2;r6][NX3;!$(N-C=O);!$(N-S);!$(N=*)]')
# C24-like side chain amide: CC(C)CCC(=O)N
sideamide = Chem.MolFromSmarts('[CH1](C)CCC(=O)[NX3]')
sideester = Chem.MolFromSmarts('[CH1](C)CCC(=O)O[CX4]')
rows = []
for i, r in sub.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(core):
        continue
    a = m.HasSubstructMatch(amineN); b = m.HasSubstructMatch(sideamide); e = m.HasSubstructMatch(sideester)
    gly = m.HasSubstructMatch(Chem.MolFromSmarts('[CH1](C)CCC(=O)N[CH2]C(=O)[OH]'))
    rows.append((i, r.formula, round(r.mono_mass,4), a, b, gly, e, r.smiles))
df = pd.DataFrame(rows, columns=['i','formula','mass','amineN','sideamide','glyamide','sideester','smiles'])
df.to_csv('train_steroids.csv', index=False)
print('steroids', len(df), 'amineN', df.amineN.sum(), 'amineN&sideamide', (df.amineN & df.sideamide).sum(), 'amineN&nonGly amide', (df.amineN & df.sideamide & ~df.glyamide).sum())
x = df[df.amineN & df.sideamide & ~df.glyamide]
for _, r in x.iterrows():
    print(r.i, r.formula, r.mass, r.smiles)
x = df[df.amineN & df.sideester]
print('--- amineN & side ester')
for _, r in x.iterrows():
    print(r.i, r.formula, r.mass, r.smiles)

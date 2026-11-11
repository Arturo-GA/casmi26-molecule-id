import sys, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
core = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
side = Chem.MolFromSmarts('[CH](C)CCC(=O)[O,N]')   # C24 bile acid side chain (acid/ester/amide)
ringoxo = Chem.MolFromSmarts('[#6;R](=O)')
ringN = Chem.MolFromSmarts('[#6;R][NX3]')
amideC24 = Chem.MolFromSmarts('[CH](C)CCC(=O)N')
forms = {}
rows = []
for i, (s, f) in enumerate(zip(ids.smiles.to_numpy(), ids.formula.to_numpy())):
    if not f.startswith('C2') and not f.startswith('C3'):
        continue
    m = Chem.MolFromSmiles(s)
    if m is None or not m.HasSubstructMatch(core) or not m.HasSubstructMatch(side):
        continue
    rows.append((i, f, s, m.HasSubstructMatch(ringoxo), m.HasSubstructMatch(ringN), m.HasSubstructMatch(amideC24)))
print('bile-acid-like identities', len(rows))
df = pd.DataFrame(rows, columns=['i', 'formula', 'smiles', 'ringoxo', 'ringN', 'amide24'])
df.to_csv('ba_identities.csv', index=False)
print(df[['ringoxo', 'ringN', 'amide24']].value_counts())

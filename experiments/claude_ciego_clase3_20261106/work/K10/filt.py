import pandas as pd, sys
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K10/pubchem_C12H14N2O3_all.csv")
print(len(df), df.columns.tolist())
pats = {
 'indole': Chem.MolFromSmarts('c1ccc2[nX3]ccc2c1'),
 'OH_indole_3_ethyl': Chem.MolFromSmarts('[OX2H1]c1ccc2[nX3]cc(CC)c2c1'),
 'any_O_benzo_indole_3_ethyl': Chem.MolFromSmarts('[OX2]c:1:c:c:c2:[nX3]:c:c(CC):c2:c:1'),
 'hydroxyindole_any_3ethyl': Chem.MolFromSmarts('[OX2H1][c;r6]~[c;r6]~*~*~c1c(CC)c[nX3]c1'),
}
gen = Chem.MolFromSmarts('[OX2H1]c1aaa2[nX3]cc(CC*)c2a1')
ind3ethyl = Chem.MolFromSmarts('c1cccc2c1c(CC[!#1])c[nX3]2')
ohring = Chem.MolFromSmarts('[OX2H1]c(:c):c')
rows = []
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.ConnectivitySMILES)
    if m is None: continue
    if m.HasSubstructMatch(pats['indole']):
        tag = []
        if m.HasSubstructMatch(ind3ethyl): tag.append('3-ethyl-X')
        if m.HasSubstructMatch(ohring): tag.append('ArOH')
        rows.append((r.pop, r.CID, ','.join(tag), str(r.Title)[:45], r.ConnectivitySMILES))
print(len(rows), 'with indole')
for x in sorted(rows, key=lambda t: (-('3-ethyl-X' in t[2]), -t[0])):
    print(x)

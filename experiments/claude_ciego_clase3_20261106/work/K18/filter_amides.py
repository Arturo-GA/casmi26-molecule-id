import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/pubchem_C13H21NO3_all.csv")
pats = {
 'acyl_aa_ethyl': Chem.MolFromSmarts('[CH3][CH2]OC(=O)[CX4][NX3]C(=O)[#6]'),
 'acyl_aa_any_ester': Chem.MolFromSmarts('[CX4]OC(=O)[CX4][NX3]C(=O)[#6]'),
 'sec_amide': Chem.MolFromSmarts('[NX3;H1]C(=O)'),
}
out = []
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(str(r['SMILES']))
    if m is None: continue
    if m.HasSubstructMatch(pats['acyl_aa_ethyl']):
        out.append(('ETHYL', r['CID'], r['PatentCount'], r['LiteratureCount'], r['SMILES'], str(r['Title'])[:50]))
    elif m.HasSubstructMatch(pats['acyl_aa_any_ester']):
        out.append(('other_ester', r['CID'], r['PatentCount'], r['LiteratureCount'], r['SMILES'], str(r['Title'])[:50]))
print(len(out))
for o in sorted(out, key=lambda x: (x[0]!='ETHYL', -x[2]-x[3])):
    print(o)

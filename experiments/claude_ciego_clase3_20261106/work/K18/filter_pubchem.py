import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
p = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/pubchem_C13H21NO3_all.csv"
df = pd.read_csv(p)
print(df.columns.tolist(), len(df))
smcol = [c for c in df.columns if 'smiles' in c.lower()][0]
pats = {
 'furan': Chem.MolFromSmarts('c1ccoc1'),
 'furfuryl_N': Chem.MolFromSmarts('[NX3;!$(N-C=O)]-[CH2]-c1ccco1'),
 'ethyl_ester': Chem.MolFromSmarts('[CH3][CH2]OC(=O)[#6]'),
 'aa_ethyl_ester': Chem.MolFromSmarts('[CH3][CH2]OC(=O)[CX4][NX3;!$(N-C=O)]'),
 'sec_amine': Chem.MolFromSmarts('[NX3;H1;!$(N-C=O)]([CX4])[CX4]'),
 'isobutyl_or_secbutyl_on_alpha': Chem.MolFromSmarts('[CX4;$(C(N)C(=O)O)]-[CX4]'),
}
rows=[]
for i,r in df.iterrows():
    m = Chem.MolFromSmiles(str(r[smcol]))
    if m is None: continue
    f = {k: m.HasSubstructMatch(v) for k,v in pats.items()}
    rows.append((f, r))
def show(cond, title, maxn=60):
    sel=[r for f,r in rows if cond(f)]
    print('\n==', title, len(sel))
    for r in sel[:maxn]:
        print({k:r[k] for k in df.columns if k!=smcol and k in ('cid','CID','pat','lit','patents','literature','name','title')}, r[smcol])
show(lambda f: f['furfuryl_N'], 'furfuryl amine (non-amide)')
show(lambda f: f['aa_ethyl_ester'], 'alpha-amino ethyl ester (amine N)')
show(lambda f: f['furan'] and f['ethyl_ester'], 'furan + ethyl ester')

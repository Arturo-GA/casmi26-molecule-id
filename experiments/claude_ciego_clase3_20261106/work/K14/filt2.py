import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('pubchem_all.csv')
pats = {
 'benzimidazole': 'c1nc2ccccc2[nX3]1',
 'bzim_2_NH': '[NX3;H1,H2;!R]c1nc2ccccc2[nX3]1',
 'amino_acid_ester_N': '[NX3][CX4]C(=O)OCC',
 'ArNH_CH_C_COOEt': 'a[NH][CH1]([CH3])C(=O)O[CH2][CH3]',
 'ArNH_CH2_COOEt': 'a[NX3][CH2]C(=O)O[CH2][CH3]',
 'methoxy_ar': 'c[OX2][CH3]',
 'indazole': 'c1ccc2[nX3]ncc2c1',
 'imidazopyridine': 'c1cn2ccccc2n1',
}
P = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
rows=[]
for r in df.itertuples():
    s=r.ConnectivitySMILES
    if '.' in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    d = {k: int(m.HasSubstructMatch(p)) for k,p in P.items()}
    d['smi']=s; d['cid']=r.CID; d['pop']=r.pop; d['title']=str(r.Title)[:60]
    rows.append(d)
t = pd.DataFrame(rows)
for k in pats: print(k, t[k].sum())
print('--- ArNH-CH(CH3)-COOEt')
for r in t[t.ArNH_CH_C_COOEt==1].itertuples(): print(r.cid, r.pop, r.smi, r.title)
print('--- benzimidazole + amino acid ester N')
for r in t[(t.benzimidazole==1)&(t.amino_acid_ester_N==1)].itertuples(): print(r.cid, r.pop, r.smi, r.title)
print('--- benzimidazole + methoxy')
for r in t[(t.benzimidazole==1)&(t.methoxy_ar==1)].itertuples(): print(r.cid, r.pop, r.smi, r.title)

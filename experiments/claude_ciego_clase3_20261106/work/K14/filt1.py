import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('pubchem_all.csv')
print(len(df), df.columns.tolist())
pats = {
 'ethyl_ester_C': '[CH3][CH2]OC(=O)[#6]',
 'ethyl_carbamate': '[CH3][CH2]OC(=O)[#7]',
 'ethyl_ester_arom': '[CH3][CH2]OC(=O)[c,$(C=*)]',
 'ArOMe': 'c[OX2][CH3]',
 'NMe': '[#7][CH3]',
 'arom_ring': 'a',
 'charged': '[+,-]',
}
P = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
rows=[]
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.ConnectivitySMILES)
    if m is None: continue
    if '.' in r.ConnectivitySMILES: continue
    d = {k: len(m.GetSubstructMatches(p)) for k,p in P.items()}
    d['smi']=r.ConnectivitySMILES; d['cid']=r.CID; d['pop']=r.pop; d['title']=r.Title
    rows.append(d)
t = pd.DataFrame(rows)
print('single comp', len(t))
for k in pats: print(k, (t[k]>0).sum())
e = t[(t.ethyl_ester_C>0)|(t.ethyl_carbamate>0)]
print('ethyl ester/carbamate:', len(e))
e = e[e.charged==0]
print('neutral ethyl ester/carbamate', len(e))
e.to_csv('ethyl_esters.csv', index=False)
print('with ArOMe', (e.ArOMe>0).sum(), ' with NMe', (e.NMe>0).sum(), ' arom', (e.arom_ring>0).sum())

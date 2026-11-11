import pandas as pd, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('../pubchem_all.csv')
S = lambda s: Chem.MolFromSmarts(s)
pats = {
 'cEster': S('[#6;!$(C=O)]C(=O)O[CH2][CH3]'),      # C-COOEt ester
 'carbam': S('[#7]C(=O)O[CH2][CH3]'),              # N-COOEt carbamate
 'NCH2COOEt': S('[#7][CH2]C(=O)O[CH2][CH3]'),
 'NCHMeCOOEt': S('[#7][CH1]([CH3])C(=O)O[CH2][CH3]'),
 'aCH2COOEt': S('a[CH2]C(=O)O[CH2][CH3]'),
 'aCOOEt': S('aC(=O)O[CH2][CH3]'),
 'aOMe': S('a[OX2][CH3]'),
 'aNMe': S('[n][CH3]'),
 'NMe': S('[NX3;!$(N-C=O)][CH3]'),
 'aCMe': S('c[CH3]'),
 'OEt_ether': S('[#6;!$(C=O)][OX2][CH2][CH3]'),
 'acidicH': S('[#7,#8;!H0;!$([NH2]);!$(N-[CH3])]'),
 'NH2': S('[NH2]'),
}
rows=[]
for r in df.itertuples():
    s=r.ConnectivitySMILES
    if '.' in s or '+' in s or '-' in s.replace('C-','') : 
        continue
    m=Chem.MolFromSmiles(s)
    if m is None: continue
    d={k:len(m.GetSubstructMatches(p)) for k,p in pats.items()}
    d['ri']=m.GetRingInfo().NumRings()
    d['arom']=sum(1 for a in m.GetAtoms() if a.GetIsAromatic())
    d['cid']=r.CID; d['pop']=r.pop; d['pat']=r.PatentCount; d['lit']=r.LiteratureCount; d['smi']=s; d['title']=r.Title; d['key']=r.key
    rows.append(d)
F=pd.DataFrame(rows)
F.to_csv('feats.csv',index=False)
print(len(F))
est = F[(F.cEster>0)|(F.carbam>0)]
print('ethyl ester or carbamate', len(est))
# with OMe or NMe heteroatom methyls >=1
e2 = est[(est.aOMe + est.aNMe + est.NMe)>=1]
print('... with >=1 heteroatom methyl', len(e2))
e3 = est[(est.aOMe + est.aNMe + est.NMe)>=2]
print('... with >=2 heteroatom methyls', len(e3))
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',80); pd.set_option('display.max_rows',500)
print(e3[['cid','pop','pat','lit','aOMe','aNMe','NMe','aCMe','smi']].sort_values('pop',ascending=False).to_string())

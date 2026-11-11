import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('pubchem_all.csv')
pats = {
 'ethyl_ester': '[CH3][CH2]OC(=O)[#6]',
 'iPr': '[CH1]([CH3])([CH3])[#6,#7]',
 'Me_adj_N': '[CH3][c,C;R]=,:[#7;R]',
 'crotonyl': '[CH3][#6;R]=,:[#6;R][#6;R](=O)',
 'pyridone': 'O=c1cccc[nH]1',
 'NH': '[#7;H1,H2]',
 'OMe_alphaN': '[CH3]O[c]:[n]',
}
P = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
rows=[]
for r in df.itertuples():
    s=r.ConnectivitySMILES
    if '.' in s or '+' in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    d = {k: int(m.HasSubstructMatch(p)) for k,p in P.items()}
    d['smi']=s; d['cid']=r.CID; d['pop']=r.pop
    rows.append(d)
t = pd.DataFrame(rows)
for k in pats: print(k, t[k].sum())
sel = t[(t.ethyl_ester==1)&(t.NH==1)&((t.iPr==1)|(t.crotonyl==1)|(t.OMe_alphaN==1))]
print(len(sel))
for r in sel.itertuples(): print(r.cid, r.pop, 'iPr' if r.iPr else '', 'MeN' if r.Me_adj_N else '', 'crot' if r.crotonyl else '', 'OMeN' if r.OMe_alphaN else '', r.smi)
print('---- crotonyl any')
for r in t[(t.crotonyl==1)&(t.ethyl_ester==1)].itertuples(): print(r.cid, r.pop, r.smi)

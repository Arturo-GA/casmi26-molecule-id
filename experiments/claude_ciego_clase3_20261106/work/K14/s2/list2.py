import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
F=pd.read_csv('feats.csv')
pat_link = Chem.MolFromSmarts('[#7,#8,c,n;!$([#7,#8]C=O)][CH2]C(=O)O[CH2][CH3]')
pat_link2 = Chem.MolFromSmarts('[#7,#8,c,n][CH1]([CH3])C(=O)O[CH2][CH3]')
me = Chem.MolFromSmarts('[CH3]')
out=[]
for r in F.itertuples():
    m=Chem.MolFromSmiles(r.smi)
    a=m.HasSubstructMatch(pat_link); b=m.HasSubstructMatch(pat_link2)
    if not (a or b): continue
    nme=len(m.GetSubstructMatches(me))-1  # minus ester CH3
    ri=m.GetRingInfo()
    # fused bicyclic aromatic?
    out.append((r.pop, r.cid, 'CH2' if a else 'CHMe', nme, r.aOMe, r.aNMe, r.aCMe, r.acidicH, r.smi))
out.sort(key=lambda x:(-x[3], -x[0]))
for o in out: print(*o)
print(len(out))

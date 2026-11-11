import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(sys.argv[1])
# C4 units able to leave as C4H8: tBu, sBu, iBu, nBu (on C, N, O, S); tert-octyl, etc.
c4 = [Chem.MolFromSmarts(s) for s in [
 '[CX4;H0](-[CH3])(-[CH3])(-[CH3])',            # tBu
 '[CX4;H1](-[CH3])(-[CH2]-[CH3])-[!#1]',        # sBu
 '[CH2](-[CX4;H1](-[CH3])-[CH3])-[!#6,a]',      # iBu on heteroatom/aromatic
 '[CH2](-[CH2]-[CH2]-[CH3])-[!#6,a]',           # nBu on heteroatom/aromatic
]]
prim = Chem.MolFromSmarts('[NX3;H2][CX4]')
prim_any = Chem.MolFromSmarts('[NX3;H2;!$(NC=O);!$(NS=O);!$(NC=S)]')
aromS = Chem.MolFromSmarts('[s]')
rows=[]
for _,r in df.iterrows():
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    nc4 = sum(len(m.GetSubstructMatches(p)) for p in c4)
    rows.append(dict(CID=r['CID'], pat=r['PatentCount'], lit=r['LiteratureCount'], frag=round(r['frag'],3), nC4=nc4,
        prim=len(m.GetSubstructMatches(prim)), primany=len(m.GetSubstructMatches(prim_any)), aromS=len(m.GetSubstructMatches(aromS)), smi=r['ConnectivitySMILES']))
t = pd.DataFrame(rows)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
print('aliphatic primary amine:', (t.prim>0).sum(), ' any primary amine:', (t.primany>0).sum())
a = t[(t.prim>0)]
print('aliph prim amine & aromS:', ((t.prim>0)&(t.aromS>0)).sum())
b = t[(t.primany>0)&(t.nC4>=2)]
print('any primary amine & >=2 C4 units:', len(b))
print(b.sort_values('frag',ascending=False).to_string())
c = t[(t.prim>0)&(t.nC4>=1)&(t.aromS>0)]
print('aliph prim amine & >=1 C4 & aromS:', len(c))
print(c.sort_values(['nC4','frag'],ascending=False).to_string())

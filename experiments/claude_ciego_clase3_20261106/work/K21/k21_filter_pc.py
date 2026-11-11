import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(sys.argv[1])
pats = {
 'tBu': Chem.MolFromSmarts('[CX4;H0](-[CH3])(-[CH3])(-[CH3])'),
 'NH2': Chem.MolFromSmarts('[NX3;H2;!$(NC=O);!$(NS=O);!$(NC=S)]'),
 'NH2_aliph': Chem.MolFromSmarts('[NX3;H2][CX4]'),
 'ArOH': Chem.MolFromSmarts('[OX2H]c'),
 'aromS': Chem.MolFromSmarts('[s]'),
 'thiazole': Chem.MolFromSmarts('c1scnc1'),
}
rows=[]
for _,r in df.iterrows():
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    d = {k: len(m.GetSubstructMatches(p)) for k,p in pats.items()}
    d.update(CID=r['CID'], pat=r['PatentCount'], lit=r['LiteratureCount'], frag=r['frag'], smi=r['ConnectivitySMILES'], key=r['key'], title=str(r['Title'])[:60])
    rows.append(d)
t = pd.DataFrame(rows)
print('total', len(t))
c1 = t[t.tBu>=2]; print('>=2 tBu', len(c1))
c2 = c1[c1.NH2>=1]; print('+ NH2 (non-amide)', len(c2))
c3 = c2[c2.aromS>=1]; print('+ aromatic S', len(c3))
c4 = c3[c3.ArOH>=1]; print('+ ArOH', len(c4))
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
print(c1.sort_values('frag',ascending=False)[['CID','pat','lit','frag','tBu','NH2','NH2_aliph','ArOH','aromS','smi']].to_string())
print('--- one tBu + NH2 + aromS')
c5 = t[(t.tBu==1)&(t.NH2>=1)&(t.aromS>=1)]
print(len(c5))
print(c5.sort_values('frag',ascending=False)[['CID','pat','lit','frag','NH2_aliph','ArOH','smi']].head(30).to_string())

import itertools
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
B = 'CC=CC=CC(=O)N1CCC23c4ccccc4NC4N(C)c5cccc6c5C42CCN(C6C2OC2(C)C)C13'
# analog with tigloyl acyl
T = 'CC=C(C)C(=O)N1CCC23c4ccccc4NC4N(C)c5cccc6c5C42CCN(C6C2OC2(C)C)C13'
S = 'CC(C)=CC(=O)N1CCC23c4ccccc4NC4N(C)c5cccc6c5C42CCN(C6C2OC2(C)C)C13'
for s in [B,T,S]:
    m = Chem.MolFromSmiles(s)
    print(CalcMolFormula(m), round(ExactMolWt(m),4), s)
def comp(atoms, mol):
    c = {}
    for a in atoms:
        at = mol.GetAtomWithIdx(a)
        c[at.GetSymbol()] = c.get(at.GetSymbol(),0)+1
        c['H'] = c.get('H',0)+at.GetTotalNumHs()
    return c
def fs(c):
    return ''.join(e+str(c[e]) for e in ['C','H','N','O'] if c.get(e))
m = Chem.MolFromSmiles(T)
singles = [b.GetIdx() for b in m.GetBonds() if b.GetBondTypeAsDouble()==1.0 and not b.GetIsAromatic()]
seen=set()
for k in (1,2,3):
    for combo in itertools.combinations(singles,k):
        em = Chem.FragmentOnBonds(m,list(combo),addDummies=False)
        frs = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
        if len(frs)!=2: continue
        cs=[comp(f,m) for f in frs]
        heavy=sorted([(c.get('C',0),c.get('N',0),c.get('O',0)) for c in cs])
        key=tuple(sorted(fs(c) for c in cs))
        if key in seen: continue
        seen.add(key)
        # report splits containing C10N piece or 15/16 split
        if heavy in ([(15,2,1),(16,2,1)],[(15,2,1),(16,2,1)]) or any((c.get('C',0),c.get('N',0),c.get('O',0))==(10,1,0) for c in cs):
            print(k, key)

"""Custom fragment check: for each SMILES, enumerate 1- and 2-bond cleavages and
check whether key ion formulas (allowing +-2 H transfers) are producible."""
import csv, sys, itertools
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# key ions (formula of cation) and intensities from view 1 ([M+H]+); neutral-fragment formula = ion - H
KEY = {'C10H10N':1.0, 'C15H19N2O':0.111, 'C16H19N2O':0.073, 'C6H10NO':0.060, 'C5H10NO':0.038, 'C10H13N2':0.019}
def comp(atoms, mol):
    c = {}
    for a in atoms:
        at = mol.GetAtomWithIdx(a)
        c[at.GetSymbol()] = c.get(at.GetSymbol(),0)+1
        c['H'] = c.get('H',0)+at.GetTotalNumHs()
    return c
def fstr(c):
    s=''
    for el in ['C','H','N','O','S','P']:
        n=c.get(el,0)
        if n>0: s+=el+(str(n) if n>1 else '')
    return s
def parse(f):
    import re
    d={}
    for el,n in re.findall(r'([A-Z][a-z]?)(\d*)',f):
        d[el]=int(n) if n else 1
    return d
KEYP = {k:parse(k) for k in KEY}
def frag_sets(mol):
    n = mol.GetNumAtoms()
    bonds = [b for b in mol.GetBonds() if b.GetBondType()==Chem.BondType.SINGLE or b.GetBondType()==Chem.BondType.AROMATIC or True]
    res = set()
    idxs = [b.GetIdx() for b in mol.GetBonds()]
    # single cuts
    for i in idxs:
        b = mol.GetBondWithIdx(i)
        if b.GetBondTypeAsDouble()!=1.0 or b.GetIsAromatic(): continue
        em = Chem.FragmentOnBonds(mol,[i],addDummies=False)
        for fr in Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False):
            res.add(frozenset(fr))
    # double cuts (ring bonds pairs and any pairs)
    singles = [i for i in idxs if mol.GetBondWithIdx(i).GetBondTypeAsDouble()==1.0 and not mol.GetBondWithIdx(i).GetIsAromatic()]
    for i,j in itertools.combinations(singles,2):
        em = Chem.FragmentOnBonds(mol,[i,j],addDummies=False)
        frs = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
        for fr in frs:
            res.add(frozenset(fr))
    return res
def check(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    found = {}
    for fr in frag_sets(mol):
        c = comp(fr, mol)
        for k,kp in KEYP.items():
            # fragment neutral-ish composition must match ion composition with H offset -3..+3
            same = all(c.get(e,0)==kp.get(e,0) for e in ['C','N','O','S','P'])
            if same:
                dh = kp.get('H',0)-c.get('H',0)
                if abs(dh)<=3:
                    if k not in found or abs(dh)<abs(found[k]): found[k]=dh
    score = sum(KEY[k] for k in found)
    return score, found
if __name__=='__main__':
    if sys.argv[1]=='--csv':
        rows = list(csv.DictReader(open(sys.argv[2],encoding='utf-8')))
        out=[]
        for r in rows:
            m = Chem.MolFromSmiles(r['SMILES'])
            if m is None or len(Chem.GetMolFrags(m))>1: continue
            if m.GetNumBonds()>60: pass
            res = check(r['SMILES'])
            if res is None: continue
            out.append((res[0], r['CID'], r['PatentCount'], r['LiteratureCount'], res[1], r['SMILES']))
        out.sort(key=lambda x:-x[0])
        for o in out[:40]:
            print('%.3f'%o[0], o[1], 'pat',o[2],'lit',o[3], o[4], o[5][:100])
    else:
        for s in sys.argv[1:]:
            print(check(s), s)

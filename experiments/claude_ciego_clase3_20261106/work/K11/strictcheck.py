"""Strict check: does a 1- or 2-bond cut split M into halves with heavy atoms C15N2O and C16N2O
(H within +-1 of C15H18 / C16H18), and does each half contain a cleavable C10N piece (indolyl-ethyl / methylindolylmethyl)?"""
import csv, sys, itertools
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
def comp(atoms, mol):
    c = {}
    for a in atoms:
        at = mol.GetAtomWithIdx(a)
        c[at.GetSymbol()] = c.get(at.GetSymbol(),0)+1
        c['H'] = c.get('H',0)+at.GetTotalNumHs()
    return c
def heavy(c):
    return (c.get('C',0),c.get('N',0),c.get('O',0),c.get('S',0))
def cuts(mol, maxcut=2):
    singles = [b.GetIdx() for b in mol.GetBonds() if b.GetBondTypeAsDouble()==1.0 and not b.GetIsAromatic()]
    for k in range(1,maxcut+1):
        for combo in itertools.combinations(singles,k):
            em = Chem.FragmentOnBonds(mol,list(combo),addDummies=False)
            frs = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
            if len(frs)==2:
                yield combo, frs
def has_c10n_piece(mol, atoms):
    # can a single cut inside 'atoms' (sub-molecule) release a C10N piece with H 9-11?
    sub_bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms and b.GetBondTypeAsDouble()==1.0 and not b.GetIsAromatic()]
    for bi in sub_bonds:
        em = Chem.FragmentOnBonds(mol,[bi],addDummies=False)
        for fr in Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False):
            fr=set(fr)
            if fr<=atoms:
                c = comp(fr,mol)
                if heavy(c)==(10,1,0,0) and 8<=c.get('H',0)<=11:
                    return True
    return False
def strict(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    best=None
    for combo, frs in cuts(mol):
        cs=[comp(f,mol) for f in frs]
        hs=sorted([heavy(c) for c in cs])
        if hs==[(15,2,1,0),(16,2,1,0)]:
            ok_h = all(abs(c.get('H',0)-18)<=2 for c in cs)
            if not ok_h: continue
            c10 = [has_c10n_piece(mol,set(f)) for f in frs]
            sc = 1 + sum(c10)
            if best is None or sc>best[0]:
                best=(sc,len(combo),[c.get('H',0) for c in cs])
    return best
if __name__=='__main__':
    if sys.argv[1]=='--csv':
        rows = list(csv.DictReader(open(sys.argv[2],encoding='utf-8')))
        n=0
        for r in rows:
            m = Chem.MolFromSmiles(r['SMILES'])
            if m is None or len(Chem.GetMolFrags(m))>1: continue
            res = strict(r['SMILES'])
            if res: 
                n+=1
                print(res, r['CID'], 'pat',r['PatentCount'],'lit',r['LiteratureCount'], r['SMILES'][:110])
        print('matches',n)
    else:
        for s in sys.argv[1:]:
            print(strict(s), s)

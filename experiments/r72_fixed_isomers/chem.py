"""Construct position isomers without using spectra, prevalence, or names."""
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as desc

COUMARIN = Chem.MolFromSmarts("O=c1ccc2ccccc2o1")
SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE


def clean(mol):
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    try:
        Chem.SanitizeMol(mol)
    except (RuntimeError, ValueError):
        return None
    return Chem.MolToSmiles(mol)


def bare(smiles):
    if "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or any(a.GetIsotope() for a in mol.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def demethyl(m, terminal):
    edit = Chem.RWMol(m)
    edit.RemoveAtom(terminal)
    return clean(edit)


def methyl_cores(m):
    atoms = set().union(*m.GetSubstructMatches(COUMARIN))
    if not atoms:
        return set()
    phenol = any(a.GetSymbol() == "O" and a.GetTotalNumHs() == 1 and
                 a.GetNeighbors()[0].GetIdx() in atoms for a in m.GetAtoms())
    parents = set()
    for a in m.GetAtoms():
        if a.GetSymbol() != "C" or a.GetTotalNumHs() != 3 or a.GetDegree() != 1:
            continue
        adj = a.GetNeighbors()[0]
        if adj.GetSymbol() == "O" and any(x.GetIdx() in atoms and x.GetIsAromatic() for x in adj.GetNeighbors()):
            parents.add(demethyl(m, a.GetIdx()))
        if phenol and adj.GetIdx() in atoms and adj.GetSymbol() == "C" and adj.GetIsAromatic():
            parents.add(demethyl(m, a.GetIdx()))
    return parents - {None}


def oxide_cores(m):
    parents = set()
    for a in m.GetAtoms():
        if a.GetSymbol() != "O" or a.GetFormalCharge() != -1 or a.GetDegree() != 1:
            continue
        n = a.GetNeighbors()[0]
        if n.GetSymbol() != "N" or n.GetFormalCharge()!=1 or n.GetDegree()!=4 or n.GetIsAromatic():
            continue
        if sum(x.GetSymbol()=="C" for x in n.GetNeighbors())!=3:
            continue
        edit = Chem.RWMol(m)
        edit.GetAtomWithIdx(n.GetIdx()).SetFormalCharge(0)
        edit.RemoveAtom(a.GetIdx())
        parents.add(clean(edit))
    return parents - {None}


def cephem_sites(m):
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]
    out = set()
    for small in rings:
        if len(small)!=4:
            continue
        ns = [i for i in small if m.GetAtomWithIdx(i).GetSymbol()=="N"]
        carbonyl = {i for i in small if any(b.GetBondType()==DOUBLE and b.GetOtherAtom(m.GetAtomWithIdx(i)).GetSymbol()=="O" for b in m.GetAtomWithIdx(i).GetBonds())}
        if len(ns)!=1 or not any(m.GetBondBetweenAtoms(ns[0],c) for c in carbonyl):
            continue
        for ring in rings:
            if len(ring)!=6 or len(ring & small)!=2 or ns[0] not in ring or not any(m.GetAtomWithIdx(i).GetSymbol()=="S" for i in ring):
                continue
            for b in m.GetBonds():
                a,c = b.GetBeginAtom(),b.GetEndAtom()
                inds={a.GetIdx(),c.GetIdx()}
                if not inds & (ring-small) or inds & small or b.GetIsAromatic():
                    continue
                if a.GetSymbol()==c.GetSymbol()=="C" and b.GetBondType() in (SINGLE,DOUBLE):
                    out.add(b.GetIdx())
    return out


def cephem_cores(m):
    parents = set()
    for i in cephem_sites(m):
        if m.GetBondWithIdx(i).GetBondType()==DOUBLE:
            edit=Chem.RWMol(m)
            edit.GetBondWithIdx(i).SetBondType(SINGLE)
            parents.add(clean(edit))
    return parents - {None}


def variants(family, core):
    m=Chem.MolFromSmiles(core)
    result={}
    def attach(i, symbol, side, oxide=False):
        edit=Chem.RWMol(m)
        new=Chem.Atom(symbol)
        if oxide:
            edit.GetAtomWithIdx(i).SetFormalCharge(1)
            new.SetFormalCharge(-1)
        edit.AddBond(i,edit.AddAtom(new),SINGLE)
        s=clean(edit)
        if s: result[s]=side
    if family=="coumarin":
        inside=set().union(*m.GetSubstructMatches(COUMARIN))
        for a in m.GetAtoms():
            if a.GetTotalNumHs()==0: continue
            if a.GetIdx() in inside and a.GetSymbol()=="C" and a.GetIsAromatic():
                attach(a.GetIdx(),"C","C-methyl")
            if a.GetSymbol()=="O" and a.GetDegree()==1 and a.GetNeighbors()[0].GetIdx() in inside and a.GetNeighbors()[0].GetIsAromatic():
                attach(a.GetIdx(),"C","O-methyl")
    elif family=="amine":
        for a in m.GetAtoms():
            if a.GetSymbol()=="N" and a.GetDegree()==3 and not a.GetFormalCharge() and not a.GetIsAromatic() and all(b.GetBondType()==SINGLE for b in a.GetBonds()) and all(x.GetSymbol()=="C" for x in a.GetNeighbors()):
                if not any(any(b.GetBondType()==DOUBLE and b.GetOtherAtom(c).GetSymbol() in ("O","S","N") for b in c.GetBonds()) for c in a.GetNeighbors()):
                    attach(a.GetIdx(),"O","N-oxide",True)
            if a.GetSymbol()=="C" and a.GetTotalNumHs()>0 and a.GetHybridization()==Chem.HybridizationType.SP3:
                attach(a.GetIdx(),"O","C-hydroxyl")
    else:
        for i in cephem_sites(m):
            b=m.GetBondWithIdx(i)
            if b.GetBondType()!=SINGLE or not all(a.GetTotalNumHs()>0 and a.GetHybridization()==Chem.HybridizationType.SP3 for a in [b.GetBeginAtom(),b.GetEndAtom()]):
                continue
            edit=Chem.RWMol(m)
            edit.GetBondWithIdx(i).SetBondType(DOUBLE)
            s=clean(edit)
            if s: result[s]="endo" if b.IsInRing() else "exo"
    return result

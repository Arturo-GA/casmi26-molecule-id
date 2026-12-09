"""Recombine observed C-geranyl chains with chemically defined flavonoid attachment sites."""
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp36"))
from generate import CORE, H, join

# The first carbon after the dummy represents the methylene attached to the aromatic carbon.
SKELETON=Chem.MolToSmiles(Chem.MolFromSmiles("[1*]CCC(C)CCCC(C)C"))
AROMATIC_CH2=Chem.MolFromSmarts("[c]-[CH2;!R]")


def sha(path):
    with path.open("rb") as f: return file_digest(f,"sha256").hexdigest()


def skeleton(mol):
    if any(a.IsInRing() or a.GetAtomicNum() not in (0,6,8) or a.GetFormalCharge() for a in mol.GetAtoms()):
        return None
    atoms=[a.GetAtomicNum() for a in mol.GetAtoms()]
    if atoms.count(6)!=10 or atoms.count(0)!=1 or atoms.count(8)>3: return None
    reduced=Chem.RWMol(mol)
    for i in reversed(range(len(atoms))):
        if atoms[i]==8: reduced.RemoveAtom(i)
    for b in reduced.GetBonds(): b.SetBondType(Chem.BondType.SINGLE)
    for a in reduced.GetAtoms():
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    reduced.ClearComputedProps()
    Chem.SanitizeMol(reduced)
    return Chem.MolToSmiles(reduced)


def attach_point(mol,atom):
    m=Chem.RWMol(mol)
    marker=Chem.Atom(0)
    marker.SetIsotope(1)
    idx=m.AddAtom(marker)
    m.AddBond(int(atom),idx,Chem.BondType.SINGLE)
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


def extract(mol):
    found=[]
    for ar,c in mol.GetSubstructMatches(AROMATIC_CH2):
        # Bound the graph walk on the substituent to avoid constructing irrelevant large radicals.
        visit=set()
        stack=[c]
        while stack and len(visit)<=13:
            i=stack.pop()
            if i in visit or i==ar: continue
            a=mol.GetAtomWithIdx(i)
            if a.IsInRing() or a.GetAtomicNum() not in (6,8): break
            visit.add(i)
            stack.extend(n.GetIdx() for n in a.GetNeighbors() if n.GetIdx()!=ar and n.GetIdx() not in visit)
        else:
            if stack or sum(mol.GetAtomWithIdx(i).GetAtomicNum()==6 for i in visit)!=10: continue
            cut=mol.GetBondBetweenAtoms(ar,c)
            frags=Chem.GetMolFrags(Chem.FragmentOnBonds(mol,[cut.GetIdx()],dummyLabels=[(1,1)]),asMols=True)
            if len(frags)!=2: continue
            for j,side in enumerate(frags):
                if skeleton(side)==SKELETON:
                    found.append((ar,Chem.MolToSmiles(side),Chem.MolToSmiles(frags[1-j])))
                    break
    return found


def structures():
    source=ROOT/"exp01/data/ice/par_smiles.json"
    assert sha(source)=="1750e47330430a67912696d6955b89043746ed92aff7455fe46f0faedf944873"
    RDLogger.DisableLog("rdApp.warning")
    chains,cores,observed=Counter(),set(),set()
    side_cache=set()
    for smi in json.loads(source.read_bytes()):
        if "." in smi or "c" not in smi or smi.count("C")<10: continue
        mol=Chem.MolFromSmiles(smi)
        if mol is None or not mol.HasSubstructMatch(AROMATIC_CH2): continue
        if any(a.GetFormalCharge() or a.GetIsotope() for a in mol.GetAtoms()): continue
        Chem.RemoveStereochemistry(mol)
        found=extract(mol)
        if not found: continue
        hits=mol.GetSubstructMatches(CORE)
        sites={hits[0][8],hits[0][10]} if len(hits)==1 else set()
        structure_id=Chem.MolToSmiles(mol)
        for ar,chain,core in found:
            if (structure_id,chain) not in side_cache:
                chains[chain]+=1
                side_cache.add((structure_id,chain))
            if ar in sites:
                cores.add(core)
                observed.add((core,chain))
    lib=json.loads((ROOT/"exp36/library.json").read_bytes())
    for a,b in lib["seen"]:
        smi=join(a,b)
        mol=Chem.MolFromSmiles(smi)
        match=mol.GetSubstructMatches(CORE)
        if len(match)!=1: continue
        for idx in (match[0][8],match[0][10]):
            if mol.GetAtomWithIdx(idx).GetTotalNumHs()==1:
                cores.add(attach_point(mol,idx))
    # RDKit gives a dummy isotope marker zero mass; validate paired masses independently by an actual join.
    mass=lambda s:Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
    assert observed
    a,b=sorted(observed)[0]
    assert abs(mass(a)+mass(b)-mass(join(a,b)))<1e-5
    result=dict(source=sha(source),code=sha(Path(__file__)),protocol=sha(HERE/"PROTOCOL.md"),
                chains=[[s,round(mass(s),7),n] for s,n in sorted(chains.items())],
                cores=[[s,round(mass(s),7)] for s in sorted(cores)],observed=sorted(observed))
    (HERE/"library.json").write_text(json.dumps(result,separators=(",",":")),encoding="utf-8")
    print("chains",len(chains),"cores",len(cores),"observed",len(observed),flush=True)


if __name__=="__main__":
    structures()

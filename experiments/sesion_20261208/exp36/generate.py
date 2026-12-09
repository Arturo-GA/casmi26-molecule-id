"""Build a library of observed flavonoid ring substituents for blind recombination."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIB = ROOT / "exp01/data/ice/par_smiles.json"
CORE = Chem.MolFromSmarts("[O,o;R]1~[#6;R](-[c;r6])~[#6;R]~[#6;R](=[O])~[c;R]2[c;R]~[c;R]~[c;R]~[c;R]~[c;R]2~1")
PT = Chem.GetPeriodicTable()
H = PT.GetMostCommonIsotopeMass(1)
PROTON = 1.007276466621
CO = 12 + PT.GetMostCommonIsotopeMass(8)
ZIP = Chem.MolzipParams()
ZIP.label = Chem.MolzipLabel.Isotope


def mass_atoms(mol, indices):
    return sum(PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + H * a.GetTotalNumHs()
               for i in indices for a in [mol.GetAtomWithIdx(i)])


def split_smiles(s):
    if "." in s or "c" not in s or "O" not in s:
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None or any(a.GetFormalCharge() or a.GetIsotope() for a in mol.GetAtoms()):
        return None
    matches = mol.GetSubstructMatches(CORE)
    if len(matches) != 1:
        return None
    x = matches[0]
    Chem.RemoveStereochemistry(mol)
    join = mol.GetBondBetweenAtoms(x[1],x[2])
    if join.IsInRing():
        return None
    cuts = [mol.GetBondBetweenAtoms(x[i],x[j]).GetIdx() for i,j in ((0,1),(3,4))]
    broken = Chem.FragmentOnBonds(mol,cuts,addDummies=False)
    parts = Chem.GetMolFrags(broken)
    if len(parts) != 2:
        return None
    a_atoms, = (part for part in parts if x[4] in part)
    split = Chem.FragmentOnBonds(mol,[join.GetIdx()],dummyLabels=[(1,1)])
    atom_ids = []
    wings = Chem.GetMolFrags(split,asMols=True,fragsMolAtomMapping=atom_ids)
    ia = next(i for i,indices in enumerate(atom_ids) if x[4] in indices)
    a,b = wings[ia],wings[1-ia]
    return (Chem.MolToSmiles(a), Chem.MolToSmiles(b), round(Descriptors.ExactMolWt(a),6),
            round(Descriptors.ExactMolWt(b),6), round(mass_atoms(mol,a_atoms),6),
            mol.GetAtomWithIdx(x[3]).GetTotalNumHs()==2)


@lru_cache(8192)
def join(a,b):
    glued = Chem.molzip(Chem.MolFromSmiles(a),Chem.MolFromSmiles(b),ZIP)
    Chem.SanitizeMol(glued)
    return Chem.MolToSmiles(glued)


def build():
    from hashlib import file_digest
    with LIB.open("rb") as f:
        source_hash = file_digest(f,"sha256").hexdigest()
    assert source_hash=="1750e47330430a67912696d6955b89043746ed92aff7455fe46f0faedf944873"
    reference = "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21"
    a,b,ma,mb,fa,saturated = split_smiles(reference)
    assert saturated and abs(fa+PROTON-153.01824)<0.0001 and abs(ma+mb-fa-PROTON-119.05024)<0.0001
    assert join(a,b)==Chem.MolToSmiles(Chem.MolFromSmiles(reference))
    left,right,seen={},{},set()
    RDLogger.DisableLog("rdApp.warning")
    pool=json.loads(LIB.read_bytes())
    for s in pool:
        info=split_smiles(s)
        if not info:
            continue
        a,b,am,bm,fa,sat=info
        if a in left:
            assert left[a]==(am,fa,sat)
        left[a]=(am,fa,sat)
        right[b]=bm
        seen.add((a,b))
    counts_a=Counter(a for a,b in seen)
    counts_b=Counter(b for a,b in seen)
    data={"source":source_hash,"catalogue":len(pool),"left":[[a,*v,counts_a[a]] for a,v in sorted(left.items())],
          "right":[[b,v,counts_b[b]] for b,v in sorted(right.items())],"seen":sorted(seen)}
    (HERE/"library.json").write_text(json.dumps(data,separators=(",",":")),encoding="utf-8")
    print("Observed halves and pairs",len(left),len(right),len(seen),flush=True)


if __name__=="__main__":
    build()

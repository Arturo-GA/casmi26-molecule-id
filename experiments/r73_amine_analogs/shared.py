import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "r72_fixed_isomers"
sys.path.insert(0,str(PREV))
from common import ROOT, TRAIN, PROTON, digest, put, read, sha, utc
from chem import Chem, bare, clean, desc, oxide_cores, variants
from metric_key import metric_key

RUN = HERE/"run"
RUN.mkdir(exist_ok=True)
CLASSES = ("N-oxide","C-hydroxyl")
TERTIARY = Chem.MolFromSmarts("[N;X3;+0;!$(N-C=[O,S,N])](-[#6])(-[#6])-[#6]")
OXIDE = Chem.MolFromSmarts("[O-]-[N+;X4](-[#6])(-[#6])-[#6]")


def hydroxyl_cores(m):
    if not m.HasSubstructMatch(TERTIARY) or m.HasSubstructMatch(OXIDE):
        return set()
    cores=set()
    for o in m.GetAtoms():
        if o.GetSymbol()!="O" or o.GetDegree()!=1 or o.GetFormalCharge() or o.GetTotalNumHs()!=1:
            continue
        c=o.GetNeighbors()[0]
        if c.GetSymbol()=="C" and c.GetHybridization()==Chem.HybridizationType.SP3:
            edit=Chem.RWMol(m)
            edit.RemoveAtom(o.GetIdx())
            core=clean(edit)
            if core:
                cores.add(core)
    return cores


def mass_tie(k):
    return digest("R73-tie"+k)

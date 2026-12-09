"""Score cross-polarity geranyl losses and independent ring fragments in frozen public panels."""
from functools import lru_cache
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

from library import HERE,ROOT,H,sha,join
from generate import PROTON,CO,split_smiles
from rank import PANELS,views,intensity
from compare import key


@lru_cache(None)
def cap(core):
    m=Chem.RWMol(Chem.MolFromSmiles(core))
    dummy,=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0]
    m.RemoveAtom(dummy)
    Chem.SanitizeMol(m)
    info=split_smiles(Chem.MolToSmiles(m))
    return (info[4],info[2]+info[3]-info[4],info[5]) if info else None


def get_windows(lib):
    ordered=sorted(enumerate(lib["cores"]),key=lambda item:item[1][1])
    masses=np.array([r[1] for _,r in ordered])
    def window(mass):
        out=[]
        if mass is None: return out
        for j,(chain,side,_) in enumerate(lib["chains"]):
            lo,hi=masses.searchsorted([mass-side-mass*1e-5,mass-side+mass*1e-5])
            for i,(core,cm) in ordered[lo:hi]:
                parts=cap(core)
                if parts:
                    fa,fb,sat=parts
                    out.append((i,j,side,fa+side-H,fb,sat))
        return out
    return window


def score(window,lib,mass,view):
    if mass is None or not {1,-1}.issubset(view):
        return dict(supported=[],best=[],vote=None)
    @lru_cache(None)
    def fragment(sign,mz):
        return intensity(view,sign,round(mz,6))
    @lru_cache(None)
    def evidence(side,fa,fb,sat):
        p=fragment(1,mass+PROTON-(side-12-H))
        n=fragment(-1,mass-PROTON-side)
        if p*n<=0: return None
        a=max(fragment(1,fa+PROTON),fragment(-1,fa-PROTON))
        b=fragment(-1,fb-PROTON)
        if sat: b=max(b,fragment(1,fb+CO-H-.00054858))
        return (round((p*n)**.5,8),round((a*b)**.5,8))
    scored={}
    for i,j,side,fa,fb,sat in window:
        pair=evidence(round(side,6),round(fa,6),round(fb,6),sat)
        if pair: scored.setdefault(pair,[]).append((i,j))
    if not scored: return dict(supported=[],best=[],vote=None)
    best=scored[max(scored)]
    unique=None
    for i,j in best:
        k=key(join(lib["cores"][i][0],lib["chains"][j][0]))
        if not k or (unique is not None and k!=unique):
            unique=None
            break
        unique=k
    return dict(supported=sorted([list(ab),members] for ab,members in scored.items()),best=best,vote=unique)


def run():
    lib=json.loads((HERE/"library.json").read_bytes())
    assert lib["protocol"]==sha(HERE/"PROTOCOL.md") and lib["code"]==sha(HERE/"library.py")
    get=get_windows(lib)
    # Compare the component arithmetic with fragmentation of the freshly reassembled full graph.
    for core,chain in lib["observed"][:40]:
        base=cap(core)
        actual=split_smiles(join(core,chain))
        if actual and base:
            cm=next(row[1] for row in lib["chains"] if row[0]==chain)
            assert abs(actual[4]-(base[0]+cm-H))<3e-5
            assert abs(actual[2]+actual[3]-actual[4]-base[1])<3e-5
    stamp=dict(protocol=lib["protocol"],library=sha(HERE/"library.json"),code=sha(HERE/"infer.py"),panels={})
    for panel,(source,_) in PANELS.items():
        path=ROOT/source/"blind/casmi_blind_panel.parquet"
        groups={mid:views(group) for mid,group in pd.read_parquet(path).groupby("molecule_id")}
        output={}
        for mid,(mass,view) in groups.items():
            window=get(mass)
            rivals=[m for m,(dm,dv) in groups.items() if m!=mid and dm and mass and set(dv)==set(view) and abs(dm-mass)>.03]
            donor=min(rivals,key=lambda m:(abs(groups[m][0]-mass),m)) if rivals else None
            real=score(window,lib,mass,view)
            # Neutral losses are relative to the donor precursor. Absolute ring ions stay on their original m/z axis.
            control=score(window,lib,*groups[donor]) if donor else dict(supported=[],best=[],vote=None)
            output[mid]=dict(mass=mass,window=len(window),donor_id=donor,real=real,donor=control)
        target=HERE/f"{panel}_blind.json"
        target.write_text(json.dumps(output,separators=(",",":")),encoding="utf8")
        stamp["panels"][panel]=dict(input=sha(path),output=sha(target))
        print(panel,"paired proposals",sum(bool(r["real"]["vote"]) for r in output.values()),flush=True)
    (HERE/"freeze.json").write_text(json.dumps(stamp,indent=2),encoding="utf8")


if __name__=="__main__":
    run()

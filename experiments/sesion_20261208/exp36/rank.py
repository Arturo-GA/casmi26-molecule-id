"""Freeze RDA evidence and matched-donor and mass-only ring predictions."""
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
from math import sqrt
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from generate import CO, HERE, PROTON, ROOT, join

sys.path.insert(0,str(ROOT/"exp23"))
from compare import PANELS


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def views(rows):
    result=defaultdict(list)
    masses=[]
    for r in rows.itertuples():
        if r.adduct not in ("[M+H]+","[M-H]-"):
            continue
        sign=1 if r.adduct=="[M+H]+" else -1
        masses.append(r.precursor_mz-sign*PROTON)
        mz,y=np.array(r.ms2_mzs),np.array(r.ms2_normalized_intensities)
        valid=np.isfinite(mz)&np.isfinite(y)&(y>0)&(mz>30)&(mz<r.precursor_mz-1.5)
        if valid.any():
            mz,y=mz[valid],y[valid]
            order=np.argsort(mz)
            result[sign].append((mz[order],y[order]/y.max()))
    return (float(np.median(masses)) if masses else None),dict(result)


def intensity(view,sign,exact):
    output=0.0
    tol=max(.003,exact*1e-5)
    for mz,y in view.get(sign,()):
        lo,hi=mz.searchsorted([exact-tol,exact+tol],side="left")
        if hi>lo:
            output=max(output,float(y[lo:hi].max()))
    return output if output>=.01 else 0.


def matching_parts(library):
    right=sorted(library["right"],key=lambda item:item[1])
    masses=np.array([r[1] for r in right])
    left=library["left"]
    observed={tuple(pair) for pair in library["seen"]}
    def get(mass):
        if mass is None:
            return []
        pairs=[]
        for a,am,fa,saturated,na in left:
            target=mass-am
            tol=mass*1e-5
            start,stop=masses.searchsorted([target-tol,target+tol])
            for b,bm,nb in right[start:stop]:
                pairs.append((a,b,round(fa,5),round(am+bm-fa,5),saturated,na*nb,(a,b) in observed))
        return pairs
    return get


def predict(candidates,view,with_spectra):
    @lru_cache(None)
    def score(fa,fb,saturated):
        a=max(intensity(view,1,fa+PROTON),intensity(view,-1,fa-PROTON))
        b=intensity(view,-1,fb-PROTON)
        if saturated:
            # C9H7O2+ for the p-hydroxyphenyl naringenin reference.
            b=max(b,intensity(view,1,fb+CO-1.00782503223-.00054858))
        return sqrt(a*b)
    pool=[]
    for a,b,fa,fb,saturated,prior,seen in candidates:
        strength=score(fa,fb,saturated) if with_spectra else 1.
        if strength:
            pool.append((strength,prior,seen,a,b))
    if not pool:
        return None
    best=min(pool,key=lambda r:(-r[0],-r[1],-r[2],r[3],r[4]))
    return dict(smiles=join(best[3],best[4]),score=best[0],prior=best[1],seen=best[2],
                indistinguishable=sum(abs(c[0]-best[0])<1e-8 for c in pool),supported=len(pool))


def run():
    path=HERE/"library.json"
    get=matching_parts(json.loads(path.read_bytes()))
    stamp={"library":sha(path),"protocol":sha(HERE/"PROTOCOL.md"),"rank":sha(__file__),
           "generate":sha(HERE/"generate.py"),"panels":{}}
    for panel,(source,_) in PANELS.items():
        spectra=ROOT/source/"blind/casmi_blind_panel.parquet"
        frame=pd.read_parquet(spectra)
        data={mid:views(rows) for mid,rows in frame.groupby("molecule_id")}
        frozen={}
        for mid,(mass,view) in data.items():
            pairs=get(mass)
            donors=[other for other,(m,v) in data.items() if other!=mid and mass is not None and
                    m is not None and set(view)==set(v) and abs(mass-m)>.03]
            donor=min(donors,key=lambda other:(abs(mass-data[other][0]),other)) if donors else None
            frozen[mid]=dict(mass=mass,pairs=len(pairs),donor_id=donor,real=predict(pairs,view,True),
                             donor=predict(pairs,data[donor][1],True) if donor else None,
                             mass_only=predict(pairs,{},False))
        output=HERE/f"{panel}_blind.json"
        output.write_text(json.dumps(frozen,sort_keys=True),encoding="utf-8")
        stamp["panels"][panel]={"input":sha(spectra),"output":sha(output)}
        print(panel,len(data),sum(r["pairs"]>0 for r in frozen.values()),sum(bool(r["real"]) for r in frozen.values()),flush=True)
    (HERE/"freeze.json").write_text(json.dumps(stamp,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()

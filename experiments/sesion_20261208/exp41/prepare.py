"""Freeze complete RDA-equivalent candidate classes for an additional forward comparison."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp36"))
from generate import CO,PROTON,join
from rank import PANELS,intensity,matching_parts,sha,views


def scope(candidates,scans):
    @lru_cache(None)
    def evidence(fa,fb,sat):
        left=[(1,fa+PROTON),(-1,fa-PROTON)]
        right=[(-1,fb-PROTON)]
        if sat:
            right.append((1,fb+CO-1.00782503223-.00054858))
        products=[intensity(scans,pa,ma)*intensity(scans,pb,mb) for pa,ma in left for pb,mb in right
                  if pa!=pb or abs(ma-mb)>max(.003,1e-5*ma)+max(.003,1e-5*mb)]
        return float(np.sqrt(max(products,default=0)))
    hits=[(evidence(fa,fb,sat),a,b) for a,b,fa,fb,sat,_,_ in candidates]
    best=max((r[0] for r in hits),default=0.)
    return sorted({join(a,b) for s,a,b in hits if s>0 and best-s<1e-8})


def run():
    get=matching_parts(json.loads((ROOT/"exp36/library.json").read_bytes()))
    previous=json.loads((ROOT/"exp37/shortlist_freeze.json").read_bytes())
    data={}
    manifest={}
    for panel,(folder,native) in PANELS.items():
        query=ROOT/folder/"blind/casmi_blind_panel.parquet"
        original=ROOT/native/"replay_ranked.csv"
        scored=ROOT/"exp37"/f"{panel}_ranks.parquet"
        assert sha(scored)==previous["panels"][panel]["ranks"] and sha(original)==previous["panels"][panel]["base"]
        df=pd.read_parquet(query)
        scans={mid:views(rows) for mid,rows in df.groupby("molecule_id")}
        report=json.loads((ROOT/"exp36"/f"{panel}_blind.json").read_bytes())
        base=pd.read_csv(original,keep_default_na=False).set_index("molecule_id").smiles
        fp={mid:g.set_index("smiles") for mid,g in pd.read_parquet(scored).groupby("molecule_id")}
        entries={}
        for mid,(mass,obs) in scans.items():
            arms={}
            pairs=get(mass)
            for arm,col in (("real","score"),("donor","donor")):
                other=mid if arm=="real" else report[mid]["donor_id"]
                evidence=scans[other][1] if other else {}
                group=scope(pairs,evidence) if 1 in evidence else []
                r=dict(query=other,class_size=len(group),rivals=base[mid].split(";")[:3],group={})
                if 0<len(group)<=512:
                    scoring=fp[mid].loc[group,col]
                    ranks=scoring.rank(ascending=False,method="max")
                    r["group"]={s:int(n) for s,n in ranks.items()}
                arms[arm]=r
            entries[mid]=arms
        path=HERE/f"{panel}_groups.json"
        path.write_text(json.dumps(entries,separators=(",",":")),encoding="utf-8")
        manifest[panel]=dict(groups=sha(path),query=sha(query))
        print(panel,[(a,sum(bool(v[a]["group"]) for v in entries.values()),
                     sum(len(v[a]["group"]) for v in entries.values())) for a in ("real","donor")],flush=True)
    (HERE/"groups_freeze.json").write_text(json.dumps(dict(protocol=sha(HERE/"PROTOCOL.md"),code=sha(__file__),
            shortlist_freeze=sha(ROOT/"exp37/shortlist_freeze.json"),panels=manifest),indent=2),encoding="utf-8")


if __name__=="__main__":
    run()

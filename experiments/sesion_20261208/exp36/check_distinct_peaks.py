"""Require non-overlapping predicted ion windows within each polarity."""
from functools import lru_cache
import json
from math import sqrt

import pandas as pd

from generate import CO, HERE, PROTON, ROOT, join
from rank import PANELS, intensity, matching_parts, sha, views


def winner(pairs,spectra):
    @lru_cache(None)
    def evidence(fa,fb,sat):
        a=[(1,fa+PROTON),(-1,fa-PROTON)]
        b=[(-1,fb-PROTON)]
        if sat:
            b.append((1,fb+CO-1.00782503223-.00054858))
        scores=[]
        for pa,ma in a:
            for pb,mb in b:
                if pa==pb and abs(ma-mb)<=max(.003,1e-5*ma)+max(.003,1e-5*mb):
                    continue
                scores.append(sqrt(intensity(spectra,pa,ma)*intensity(spectra,pb,mb)))
        return max(scores,default=0.)
    candidates=[(evidence(fa,fb,sat),prior,observed,a,b) for a,b,fa,fb,sat,prior,observed in pairs]
    hits=[c for c in candidates if c[0]>0]
    if not hits:
        return None
    score,n,seen,a,b=min(hits,key=lambda c:(-c[0],-c[1],-c[2],c[3],c[4]))
    return {"smiles":join(a,b),"score":score,"indistinguishable":sum(abs(c[0]-score)<1e-8 for c in hits)}


def audit():
    get=matching_parts(json.loads((HERE/"library.json").read_bytes()))
    summary={}
    for panel,(source,_) in PANELS.items():
        records=json.loads((HERE/f"{panel}_blind.json").read_bytes())
        frames=pd.read_parquet(ROOT/source/"blind/casmi_blind_panel.parquet")
        data={mid:views(g)[1] for mid,g in frames.groupby("molecule_id")}
        change={}
        ties={}
        for arm in ("real","donor"):
            change[arm]=[]
            ties[arm]=[]
            for mid,r in records.items():
                donor=mid if arm=="real" else r["donor_id"]
                w=winner(get(r["mass"]),data[donor]) if donor else None
                old=r[arm]
                if (w or {}).get("smiles")!=(old or {}).get("smiles"):
                    change[arm].append(dict(mid=mid,old=old,new=w))
                if w and old and w["indistinguishable"]!=old["indistinguishable"]:
                    ties[arm].append(mid)
        summary[panel]=dict(changed=change,ties_changed=ties)
    path=HERE/"distinct_ions.json"
    path.write_text(json.dumps(dict(previous=sha(HERE/"freeze.json"),panels=summary),indent=2),encoding="utf-8")
    print({p:{k:len(v) for k,v in r["changed"].items()} for p,r in summary.items()})


if __name__=="__main__":
    audit()

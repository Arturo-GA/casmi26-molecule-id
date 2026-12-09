"""Apply the already fixed rules of Exp70 to every new identity in shared windows."""

from collections import defaultdict
from pathlib import Path
import sys

import pandas as pd

from freeze_cohort import HERE, ROOT, first
from rank_panel import model_bank, common, guards, unique_top


def main(model):
    path=HERE/"cohort_freeze.json"
    sealed=first.read(path)
    assert sealed["protocol"]==first.sha(HERE/"PROTOCOL.md")
    pools=defaultdict(list)
    frames={}
    for panel,records in sealed["cohort"].items():
        q=ROOT/first.PANELS[panel]/"blind/casmi_blind_panel.parquet"
        assert first.sha(q)==sealed["denominators"][panel]["query_sha"]
        frames[panel]=pd.read_parquet(q)
        for mid,row in records.items():
            pools[row["formula"]+"_"+row["sign"]].append((panel,mid,row))
    out=HERE/("ranks_"+model)
    out.mkdir(exist_ok=True)
    for stem,group in pools.items():
        rec=sealed["windows"][stem][model]
        dest=out/(stem+".json")
        deps=dict(cohort=first.sha(path),source=rec["sha256"],code=first.sha(Path(__file__)))
        if dest.exists() and first.read(dest)["deps"]==deps:
            continue
        file=ROOT/rec["file"]
        assert first.sha(file)==rec["sha256"]
        formula,sign=stem.split("_")
        bank,_=model_bank(file,formula,sign,model)
        result={}
        for panel,mid,row in group:
            result[mid]={}
            cutoff=row["neutral_mass"] + first.PROTON*(1 if sign=="pos" else -1)-1.5
            frame=frames[panel]
            for origin,who in (("real",mid),("donor",row["donor"])):
                view=frame[frame.molecule_id.eq(who)&frame.adduct.eq(first.ADDUCT[sign])]
                assert len(view)
                result[mid][origin]=common.query_ranks(bank,view,cutoff)[1]
        common.scoring.save(dest,dict(deps=deps,rows=result))
        print(model,stem,len(group),flush=True)


def freeze():
    cert=first.read(HERE/"cohort_freeze.json")
    path=ROOT/"exp64/blind.json"
    assert first.sha(path)==cert["base"]
    saved=first.read(path)
    protected=guards()
    final={}
    inputs={}
    for panel,mids in cert["cohort"].items():
        for mid,row in mids.items():
            base=saved[panel][mid]["actual"]["frnet_ice_tail"]
            stem=row["formula"]+"_"+row["sign"]
            ranks=[]
            for model in ("iceberg","glacier"):
                p=HERE/("ranks_"+model)/(stem+".json")
                ranks.append(first.read(p)["rows"][mid])
                inputs[p.relative_to(HERE).as_posix()]=first.sha(p)
            arms={}
            for origin in ("real","donor"):
                i,g=[r[origin] for r in ranks]
                for name,ratings in (("ice",[i]),("glacier",[g]),("consensus",[i,g])):
                    tail=common.select(base,*ratings)
                    leaders=[unique_top(r) for r in ratings]
                    head=leaders[0] if mid not in protected and len(set(leaders))==1 and leaders[0] in base[1:5] else None
                    arms[origin+"_"+name]=dict(head=([head]+[k for k in base if k!=head]) if head else base,
                                               tail=base[:25-len(tail)]+tail)
            final[mid]=dict(panel=panel,window=stem,base=base,arms=arms)
    common.scoring.save(HERE/"freeze.json",dict(cohort=first.sha(HERE/"cohort_freeze.json"),inputs=inputs,rows=final))


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        main(sys.argv[1])

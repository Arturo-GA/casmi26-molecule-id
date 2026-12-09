"""Evaluate shared-window transfer with and without a test-independent formula cache."""

import importlib.util
from pathlib import Path
import json
import sys

import pandas as pd

from freeze_cohort import HERE, ROOT, first
sys.path.insert(0,str(ROOT/"exp68"))
from cache_policy import select


def main():
    module=importlib.util.spec_from_file_location("transfer_metrics", ROOT/"exp70/evaluate.py")
    metric=importlib.util.module_from_spec(module)
    module.loader.exec_module(metric)
    freeze=HERE/"freeze.json"
    cert=first.read(freeze)
    c=first.read(HERE/"cohort_freeze.json")
    assert cert["cohort"]==first.sha(HERE/"cohort_freeze.json")
    assert all(first.sha(HERE/f)==h for f,h in cert["inputs"].items())
    rows=[]
    for panel in c["cohort"]:
        for lab in first.read(ROOT/first.PANELS[panel]/"labels.json"):
            mid=lab["molecule_id"]
            if mid not in cert["rows"]:
                continue
            r=cert["rows"][mid]
            assert r["panel"]==panel
            truth=lab["truth_metric_key"]
            ranks={a:{k:metric.rank(v[k],truth) for k in ("head","tail")} for a,v in r["arms"].items()}
            changed={a:{k:v[k]!=r["base"] for k in ("head","tail")} for a,v in r["arms"].items()}
            rows.append(dict(panel=panel,mid=mid,name=lab["name"],formula=r["window"].split("_")[0],
                             available=dict(iceberg=True,glacier=True),base=metric.rank(r["base"],truth),ranks=ranks,changed=changed))
    assert len(rows)==sum(g["shared"] for g in c["denominators"].values())
    total=sum(g["unexposed"] for g in c["denominators"].values())
    assert total>=len(rows)
    full=metric.summarize(rows)
    stats={p:metric.summarize(subset) for p in c["cohort"] if (subset:=[r for r in rows if r["panel"]==p])}
    index=pd.read_parquet(ROOT/"exp68/cache_universe.parquet")
    released=Path(first.read(ROOT/"exp56/enveda_public.json")["source"])
    examples=pd.read_parquet(released,columns=["molecular_formula","inchikey14"],
                             filters=[("ingest_lib","=","enveda-np-examples")]).drop_duplicates()
    sets={"enveda":set(examples.molecular_formula)}
    assert len(examples)==250 and len(sets["enveda"])==240
    for b in (50000,250000,1000000,5000000):
        for rule in ("density","frequency"):
            sets[f"{rule}_{b}"]=select(index,rule,b)[0]
    caches={}
    for policy,formulas in sets.items():
        included=[r for r in rows if r["formula"] in formulas]
        delta=sum(metric.rr(r["ranks"]["real_consensus"]["head"])-metric.rr(r["base"]) for r in included)
        caches[policy]=dict(included=len(included),delta_per_eligible=delta/len(rows),delta_per_remaining=delta/total)
    out=dict(cohort=first.sha(HERE/"cohort_freeze.json"),seal=first.sha(freeze),remaining=total,summary=full,
             by_source=stats,cache=caches,rows=rows)
    (HERE/"results.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(len(rows),full["misses"],full["arms"]["real_consensus"],flush=True)


if __name__=="__main__":
    main()

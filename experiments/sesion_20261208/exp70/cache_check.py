"""Transfer the preselected Exp68 public-data cache budgets to the unopened cohort."""

from pathlib import Path
import json
import sys

import pandas as pd

from cohort import HERE, ROOT, first
sys.path.insert(0, str(ROOT/"exp68"))
from cache_policy import select


def main():
    indexes=pd.read_parquet(ROOT/"exp68/cache_universe.parquet")
    cohort={mid:r for g in first.read(HERE/"cohort.json").values() for mid,r in g.items()}
    outcomes=first.read(HERE/"results.json")
    rows=sum(outcomes["rows"].values(),[])
    report={}
    for budget in (50000,250000,1000000,5000000):
        report[budget]={}
        for policy in ("density","frequency"):
            keep,used=select(indexes,policy,budget)
            covered=[r for r in rows if cohort[r["mid"]]["formula"] in keep]
            deltas={}
            for name in ("real_consensus","real_ice","real_glacier","donor_consensus"):
                cases=[(r["base"],r["ranks"][name]["head"]) for r in covered]
                deltas[name]=dict(first_gain=sum(b==1 and a!=1 for a,b in cases),
                                  first_loss=sum(b!=1 and a==1 for a,b in cases),
                                  delta_mrr=sum((1/b if b else 0)-(1/a if a else 0) for a,b in cases)/len(rows))
            report[budget][policy]=dict(estimated_ion_mass_rows=used,covered=len(covered),heads=deltas)
    (HERE/"cache_sensitivity.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print([(k,[(p,d["covered"],d["heads"]["real_consensus"]) for p,d in v.items()]) for k,v in report.items()])


if __name__=="__main__":
    main()

"""Quantify overlap of independently sourced evidence on omitted true candidates."""
import json
import sys

import numpy as np
import pandas as pd

from features import HERE,ROOT,PANELS,FAMILIES
from compare import rank


def run(limit):
    output=HERE if limit==10 else HERE/"wide"
    report={}
    for panel,(source,_) in PANELS.items():
        df=pd.read_parquet(output/f"{panel}_features.parquet")
        lists=json.loads((output/f"{panel}_lists.json").read_bytes())
        labels=pd.read_json(ROOT/source/"labels.json").set_index("molecule_id")
        new=df[df.native_rank==0].copy()
        new["votes"]=(new[FAMILIES]>0).sum(axis=1)
        new["correct"]=new.metric_key==new.molecule_id.map(labels.truth_metric_key)
        omitted=sum(rank(lists[mid],k)==0 for mid,k in labels.truth_metric_key.items())
        found=new[new.correct]
        dist={str(n):dict(candidates=int(len(g)),correct=int(g.correct.sum())) for n,g in new.groupby("votes")}
        multi=found[found.votes>=2]
        base_heads=[rank(lists[mid],k) for mid,k in labels.truth_metric_key.items()]
        # Upper bound for this exact one-head, one-tail policy using an omniscient final selector.
        head_gain=sum(1-1/r for r in base_heads if 1<r<=5)
        tail_gain=sum(1/min(25,len(lists[mid])+1) for mid in found.molecule_id)
        report[panel]=dict(queries=len(lists),omissions=omitted,reachable_by_one_or_more=len(found),reachable_multi=len(multi),
            correct_by_families={f:int((found[f]>0).sum()) for f in FAMILIES},new_candidate_precision_cells=dist,
            head_opportunity=sum(1<r<=5 for r in base_heads),omniscient_head_delta=head_gain/len(lists),
            omniscient_tail_delta=tail_gain/len(lists),multisupported_names=[labels.at[m,"name"] for m in multi.molecule_id])
    (output/"complementarity.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    for panel,v in report.items():print(panel,v["omissions"],v["reachable_by_one_or_more"],v["reachable_multi"])


if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 10)

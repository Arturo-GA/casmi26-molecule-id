"""Compare the frozen chemistry arms and keep the matched-input local control separate."""
import json
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp46"))
from library import sha
from infer import PANELS,key
from compare import rank,apply,summarize


def run():
    freeze=json.loads((HERE/"chemical_freeze.json").read_bytes())
    assert freeze["protocol"]==sha(HERE/"PROTOCOL.md") and freeze["code"]==sha(HERE/"chemistry.py")
    report={}
    for panel,(src,rp) in PANELS.items():
        replay=ROOT/rp
        old=ROOT/src
        path=HERE/f"{panel}_chemical_scores.json"
        assert sha(path)==freeze["panels"][panel]["output"]
        scores=json.loads(path.read_bytes())
        labels=pd.read_json(old/"labels.json").set_index("molecule_id")
        table=replay/"replay_ranked.csv"
        assert sha(table)==json.loads((replay/"replay_audit.json").read_bytes())["final_sha"]
        native=pd.read_csv(table,keep_default_na=False)
        refs=json.loads((ROOT/"exp23"/f"{panel}_blind.json").read_bytes())
        ev=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        known=dict(zip(ev.smiles,ev.metric_key))
        local={}
        if panel=="rypar":
            fz=pd.read_parquet(HERE/"full1/scores.parquet",columns=["molecule_id","metric_key","fz_expanded"])
            for mid,g in fz.groupby("molecule_id"):
                local[mid]=g.sort_values(["fz_expanded","metric_key"],ascending=[False,True]).metric_key.tolist()[:25]
        rows=[]
        for mid,s in native.itertuples(index=False):
            rec=scores[mid]
            original=[known[t] if t in known else key(t) for t in s.split(";") if t]
            baselines={"exp19_original_input":apply(original,refs[mid],"ice_tail")}
            if mid in local:baselines["local_full1_expanded"]=local[mid]
            truth=labels.at[mid,"truth_metric_key"]
            for arm,bucket in rec["arms"].items():
                top=max(bucket.values(),default=None)
                best=[k for k,v in bucket.items() if abs(v-top)<1e-8]
                pred=best[0] if len(best)==1 else None
                loc=sum(v>=bucket[truth]-1e-8 for v in bucket.values()) if truth in bucket else 0
                for base,lst in baselines.items():
                    final=lst[:24]+[pred] if pred and pred not in lst else lst
                    rows.append(dict(molecule_id=mid,name=labels.at[mid,"name"],arm=arm,baseline=base,original_rank=rank(lst,truth),
                        final_rank=rank(final,truth),insertions=int(lst!=final),eligible=len(bucket),voted=bool(pred),
                        exact=pred==truth,conditional_truth_rank=loc,has_dehydrated="[M-H2O+H]+" in rec["views"]))
        df=pd.DataFrame(rows)
        df.to_csv(HERE/f"{panel}_chemical_pairs.csv",index=False)
        report[panel]={}
        for (base,arm),g in df.groupby(["baseline","arm"]):
            v=summarize(g)
            v.update(votes=int(g.voted.sum()),exact=int(g.exact.sum()),truth_in_window=int((g.conditional_truth_rank>0).sum()),
                     names_rescued=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist(),
                     names_lost=g[g.original_rank.gt(0)&g.final_rank.eq(0)].name.tolist())
            report[panel].setdefault(base,{})[arm]=v
        print(panel,report[panel]["exp19_original_input"]["primary"],flush=True)
    (HERE/"chemical_results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    run()

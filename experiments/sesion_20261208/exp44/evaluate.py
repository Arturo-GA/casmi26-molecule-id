"""Score the frozen adduct projections and their controls using CASMI connectivity."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from project import HERE,ROOT,sha,canonical


def evaluate(bank="parent"):
    output=HERE if bank=="parent" else HERE/"isdb"
    freeze=json.loads((output/"freeze.json").read_bytes())
    assert sha(HERE/("project.py" if bank=="parent" else "isdb.py"))==freeze["code"]
    assert sha(HERE/("PROTOCOL.md" if bank=="parent" else "ISDB.md"))==freeze["protocol"]
    summary={}
    for source,stamp in freeze["panels"].items():
        assert sha(output/f"{source}_scores.json")==stamp["scores"]
        scores=json.loads((output/f"{source}_scores.json").read_bytes())
        labels=json.loads((HERE/f"{source}_labels.json").read_bytes())
        exposure=None
        if source!="enveda":
            table="train_overlap.parquet" if source=="nihnp" else "tuebingen_train_overlap.parquet"
            exposure=pd.read_parquet(ROOT/"external"/table).set_index("query_raw_key").in_train_metric.to_dict()
        assert set(labels)==set(scores)
        pairs=[]
        for mid,g in scores.items():
            raw,smi=labels[mid]
            truth=canonical(smi)
            donor=canonical(labels[g["donor"]][1])
            if not truth: raise ValueError("Unscorable structure")
            result=dict(mid=mid,truth=truth,rows=g["rows"],train=True if exposure is None else bool(exposure[raw]),
                        coherent_scans=len(g["evidence"]["coherent"]),donor_scans=len(g["evidence"]["donor"]),
                        donor_is_same_connectivity=truth==donor)
            for arm,values in g["rankings"].items():
                r=sum(value>=values[truth] for value in values.values()) if truth in values else 0
                result[arm]=r if r<=25 else 0
            pairs.append(result)
        raw_frame=pd.DataFrame(pairs)
        raw_frame.to_csv(output/f"{source}_pairs.csv",index=False)
        frame=raw_frame[~raw_frame.donor_is_same_connectivity].sort_values("mid").drop_duplicates("truth")
        groups={"all":frame,"signal_available":frame[frame.coherent_scans>0],"absent_from_train":frame[~frame.train]}
        report={"audit":{"raw_queries":len(raw_frame),"same_identity_donors_excluded":int(raw_frame.donor_is_same_connectivity.sum()),
                         "distinct_connectivities_before_exclusions":raw_frame.truth.nunique(),"retained":len(frame)}}
        for group,part in groups.items():
            if not len(part):
                report[group]=dict(queries=0)
                continue
            b=part.proton
            result=dict(queries=len(part),metric_identities=part.truth.nunique(),effective_windows=int((part.rows>0).sum()),
                        base_misses=int((b==0).sum()),arms={})
            for arm in ("proton","coherent","donor","translated","direct"):
                a=part[arm]
                mrr=(1/a.replace(0,np.nan)).fillna(0)
                d=(mrr-(1/b.replace(0,np.nan)).fillna(0)).to_numpy()
                rng=np.random.default_rng(174401)
                interval=np.quantile(rng.choice(d,size=(4000,len(d))).mean(axis=1),[.025,.975])
                result["arms"][arm]=dict(top1=int((a==1).sum()),top25=int((a>0).sum()),rescued=int(((b==0)&(a>0)).sum()),
                    lost=int(((b>0)&(a==0)).sum()),mrr=float(mrr.mean()),delta=float(d.mean()),ci95=interval.tolist())
            report[group]=result
        summary[source]=report
        print(source,report["all"],flush=True)
    (output/"results.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__=="__main__":
    evaluate(*sys.argv[1:])

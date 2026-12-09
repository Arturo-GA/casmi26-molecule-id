"""Hold the simulator fixed and vary the preselection of exact same candidates."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from evaluate import OUT, evaluate_arm, summary


def paired(full, restricted):
    ix = full.set_index("query_raw_key")
    other = restricted.set_index("query_raw_key").reindex(ix.index)
    delta = ix.rr25.to_numpy() - other.rr25.to_numpy()
    rng = np.random.default_rng(1207)
    draws = rng.choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
    return {"delta_mrr":float(delta.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist(),
            "improved":int((delta>0).sum()),"worsened":int((delta<0).sum()),
            "recovered_top1":int(((ix["rank"]==1)&(other["rank"]!=1)).sum()),
            "lost_top1":int(((ix["rank"]!=1)&(other["rank"]==1)).sum()),
            "recovered_top25":int(((ix.rr25>0)&(other.rr25==0)).sum()),
            "lost_top25":int(((other.rr25>0)&(ix.rr25==0)).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefilter",type=Path)
    p.add_argument("--feature",default="fpnet_fz")
    p.add_argument("--panel",default="np")
    a = p.parse_args()
    idcol = "query_raw_key"
    with sqlite3.connect(OUT / "metric_keys.sqlite") as db:
        mapping = dict(db.execute("SELECT s,k FROM metric"))
    queries = pd.read_parquet(OUT / f"{a.panel}_queries.parquet")
    queries["truth_metric_key"] = queries.truth_smiles.map(mapping)
    original = pd.read_parquet(OUT / f"{a.panel}_lotus.parquet")
    before = pd.read_parquet(a.prefilter)
    original = original.merge(before[[idcol,"source_smiles",a.feature]],on=[idcol,"source_smiles"],
                              how="left",validate="1:1")
    original["metric_key"] = original.source_smiles.map(mapping)
    if queries.truth_metric_key.isna().any() or original.metric_key.isna().mean() > .01:
        raise ValueError("canonicalization cache incomplete")
    original = original.dropna(subset=["metric_key"]).groupby([idcol,"metric_key"],as_index=False).agg(
        {"score":"max",a.feature:"max"})
    tested = original.dropna(subset=[a.feature]).sort_values([idcol,a.feature,"metric_key"],
                                                             ascending=[True,False,True]).copy()
    tested["pre_rank"] = tested.groupby(idcol).cumcount()+1
    complete,_ = evaluate_arm(original,queries,"full")
    result = {"full":summary(complete),"full_pairs":len(original),"scorable_prefilter_pairs":len(tested)}
    parts = [complete]
    for k in (25,60,600):
        restricted,_ = evaluate_arm(tested[tested.pre_rank<=k],queries,f"top{k}")
        result[str(k)] = {"restricted":summary(restricted),"full_minus_restricted":paired(complete,restricted),
                          "windows_over_k":int((tested.groupby(idcol).size()>k).sum())}
        parts.append(restricted)
    base = OUT / f"{a.panel}_lotus_vs_{a.feature}"
    base.with_suffix(".json").write_text(json.dumps(result,indent=2))
    pd.concat(parts).to_parquet(base.with_suffix(".parquet"),index=False)
    print(json.dumps(result),flush=True)

if __name__ == "__main__":
    main()

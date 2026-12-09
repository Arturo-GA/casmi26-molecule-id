"""Compute exact-connectivity ranks for frozen candidate scores, including misses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

from retrieve import OUT, REPO


def canonicalize(chunk, repo):
    sys.path.insert(0, str(repo / "tools"))
    from metric_key import metric_key
    return [(s, metric_key(s)) for s in chunk]


def metric_mapping(smiles, repo):
    db = sqlite3.connect(OUT / "metric_keys.sqlite", timeout=120)
    db.execute("CREATE TABLE IF NOT EXISTS metric (s TEXT PRIMARY KEY,k TEXT)")
    mapping = dict(db.execute("SELECT s,k FROM metric"))
    needed = sorted(set(smiles).difference(mapping))
    print("additional metric keys",len(needed),flush=True)
    chunks = [needed[i:i+100] for i in range(0,len(needed),100)]
    if chunks:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for batch in pool.map(canonicalize, chunks, repeat(repo)):
                db.executemany("INSERT OR IGNORE INTO metric VALUES (?,?)", batch)
                db.commit()
                mapping.update(batch)
    db.close()
    return mapping


def ranked(scores, column):
    active = scores[scores[column]>0].sort_values(["query_raw_key",column,"metric_key"],
                                                  ascending=[True,False,True])
    active = active.copy()
    active["rank"] = active.groupby("query_raw_key").cumcount() + 1
    return active


def evaluate_arm(scores, queries, name):
    keys = ["query_raw_key","metric_key"]
    data = scores.dropna(subset=["metric_key"]).groupby(keys,as_index=False).score.max()
    active = ranked(data,"score")
    oracle = data.merge(queries[["query_raw_key","truth_metric_key"]], on="query_raw_key")
    oracle = set(oracle.loc[oracle.metric_key==oracle.truth_metric_key,"query_raw_key"])
    res = queries[["query_raw_key","truth_metric_key","neutral_mass","npos","nneg"]].copy()
    res["arm"] = name
    res["covered"] = res.query_raw_key.isin(oracle)
    res["eligible"] = res.query_raw_key.map(data.groupby("query_raw_key").size()).fillna(0).astype(int)
    res["active"] = res.query_raw_key.map(active.groupby("query_raw_key").size()).fillna(0).astype(int)
    ranks = active.merge(queries[["query_raw_key","truth_metric_key"]], on="query_raw_key")
    ranks = ranks.loc[ranks.metric_key==ranks.truth_metric_key].set_index("query_raw_key")["rank"]
    res["rank"] = res.query_raw_key.map(ranks).fillna(0).astype(int)
    res["rr25"] = 1 / res["rank"].where(res["rank"].between(1,25), np.inf)
    harmonic = np.r_[0, np.cumsum(1/np.arange(1,26))]
    res["permuted_rr25_expected"] = np.where(res.covered,harmonic[np.minimum(res.active,25)]/np.maximum(res.eligible,1),0.)
    return res,active


def summary(rows):
    return {"n":len(rows),"covered":int(rows.covered.sum()),"top1":int((rows["rank"]==1).sum()),
            "top2":int(rows["rank"].between(1,2).sum()),"top25":int(rows["rank"].between(1,25).sum()),
            "mrr25":float(rows.rr25.mean()),"permuted_mrr25":float(rows.permuted_rr25_expected.mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",default="np")
    p.add_argument("--repo",type=Path,default=REPO)
    p.add_argument("--sources",nargs="+",default=["ice","lotus"])
    p.add_argument("--key-cache-only",action="store_true")
    args = p.parse_args()
    queries = pd.read_parquet(OUT / f"{args.panel}_queries.parquet")
    frames = {s:pd.read_parquet(OUT / f"{args.panel}_{s}.parquet") for s in args.sources}
    smiles = set(queries.truth_smiles)
    for df in frames.values():
        smiles.update(df.source_smiles)
    mapping = metric_mapping(smiles,args.repo)
    if args.key_cache_only:
        return
    queries["truth_metric_key"] = queries.truth_smiles.map(mapping)
    if queries.truth_metric_key.isna().any():
        raise ValueError("Missing metric identity in query")
    features = ["query_raw_key","metric_key"]
    metrics, details, ranked_rows = {},[],[]
    def add_arm(frame,name):
        ranks,active = evaluate_arm(frame,queries,name)
        metrics[name] = summary(ranks)
        details.append(ranks)
        ranked_rows.append(active.loc[active["rank"]<=25].assign(arm=name))
        print(name, metrics[name],flush=True)
        return active

    for source, df in frames.items():
        df["metric_key"] = df.source_smiles.map(mapping)
        add_arm(df,source)
    if len(frames)>1:
        union = pd.concat(frames.values())[features].dropna().drop_duplicates()
        contributions = []
        for df in frames.values():
            active = ranked(df.groupby(features,as_index=False).score.max(),"score")
            contributions.append(active[features].assign(score=1/(10+active["rank"])))
        fusion = pd.concat(contributions).groupby(features,as_index=False).score.sum()
        add_arm(union.merge(fusion,on=features,how="left").fillna({"score":0}),"fusion")
    out_name = args.panel
    if len(frames)==1:
        out_name += "_" + next(iter(frames))
    pd.concat(details).to_parquet(OUT / f"{out_name}_ranks.parquet",index=False)
    pd.concat(ranked_rows).to_parquet(OUT / f"{out_name}_top25.parquet",index=False)
    (OUT / f"{out_name}_metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False))

if __name__ == "__main__":
    main()

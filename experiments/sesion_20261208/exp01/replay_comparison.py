"""Evaluate predeclared additions on the exact queries from a labeled baseline replay."""
import argparse
import json
import pandas as pd

from evaluate import OUT, REPO, evaluate_arm, metric_mapping, summary
from compare_windows import paired


def unique(values):
    return list(dict.fromkeys(v for v in values if pd.notna(v)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True)
    p.add_argument("--shortlist",required=True,help="CSV with query_raw_key,rank,candidate_smiles or smiles")
    p.add_argument("--label",required=True)
    p.add_argument("--arm",default=None,help="optional value in baseline CSV arm column")
    p.add_argument("--eligible",help="optional parquet with query_raw_key of preselected cohort")
    p.add_argument("--explore-ice",action="store_true",help="evaluate frozen secondary-position ICE rule on R10")
    a = p.parse_args()
    idcol = "query_raw_key"
    queries = pd.read_parquet(OUT / f"{a.panel}_queries.parquet")
    orig = pd.read_csv(a.shortlist)
    if a.arm is not None:
        orig = orig[orig.arm==a.arm]
    if a.eligible:
        ids = set(pd.read_parquet(a.eligible)[idcol])
        orig = orig[orig[idcol].isin(ids)]
    orig = orig.sort_values([idcol,"rank"],kind="stable")
    queries = queries[queries[idcol].isin(orig[idcol])].copy()
    assert len(queries)>0 and queries[idcol].nunique()==orig[idcol].nunique()
    orig = orig.rename(columns={"candidate_smiles":"smiles"})
    source_frames = {}
    smiles = set(queries.truth_smiles).union(orig.smiles.dropna())
    for source in ('lotus', 'ice'):
        frame = pd.read_parquet(OUT / f"{a.panel}_{source}.parquet")
        source_frames[source] = frame.loc[frame[idcol].isin(queries[idcol])].copy()
        smiles.update(source_frames[source].source_smiles)
    mapping = metric_mapping(smiles,REPO)
    queries["truth_metric_key"] = queries.truth_smiles.map(mapping)
    orig["metric_key"] = orig.smiles.map(mapping)
    sources = {}
    for s,df in source_frames.items():
        df["metric_key"] = df.source_smiles.map(mapping)
        sources[s] = df.dropna(subset=["metric_key"]).groupby([idcol,"metric_key"],as_index=False).score.max()
    records = []
    touch = []
    for key, group in orig.groupby(idcol):
        base = unique(group.metric_key)
        if len(base)>25:
            raise ValueError("Invalid baseline ranking")
        first = {}
        for s,df in sources.items():
            ranked = df[(df[idcol]==key)&(df.score>0)].sort_values(["score","metric_key"],ascending=[False,True])
            first[s] = list(zip(ranked.metric_key,ranked.score))
        lotus,ice = first["lotus"],first["ice"]
        both = bool(lotus and ice and lotus[0][0]==ice[0][0])
        isdb = bool(len(lotus)>=2 and lotus[0][1]>=.70 and lotus[0][1]-lotus[1][1]>=.10)
        combo = unique([lotus[0][0],*base])[:25] if both else base
        insert = unique([*base[:1],lotus[0][0],*base[1:]])[:25] if isdb else base
        variants = {"base":base, "agree_at_1":combo, "lotus_at_2":insert}
        if a.explore_ice:
            passes = len(ice)>=2 and ice[0][1]>=.70 and ice[0][1]-ice[1][1]>=.10
            variants["ice_at_2"] = unique([*base[:1],ice[0][0],*base[1:]])[:25] if passes else base
        touch.append({idcol:key, **{arm:ids!=base for arm,ids in variants.items() if arm!="base"}})
        for arm, ids in variants.items():
            for rank,candidate in enumerate(ids,1):
                records.append((key,candidate,1/rank,arm))
    rows = pd.DataFrame(records,columns=[idcol,"metric_key","score","arm"])
    ranks,metrics = {},{}
    for arm, frame in rows.groupby("arm"):
        ranks[arm],_ = evaluate_arm(frame,queries,arm)
        metrics[arm] = summary(ranks[arm])
    for arm in rows.arm.unique():
        if arm == "base":
            continue
        metrics[arm]["against_base"] = paired(ranks[arm],ranks["base"])
    for s,df in sources.items():
        full,_ = evaluate_arm(df,queries,s+"_all")
        restricted,_ = evaluate_arm(df.merge(orig[[idcol,"metric_key"]].drop_duplicates(),on=[idcol,"metric_key"]),
                                     queries,s+"_within_baseline")
        ranks[s+"_all"],ranks[s+"_within_baseline"] = full,restricted
        metrics[s+"_all_vs_within_baseline"] = {"all":summary(full),"within":summary(restricted),
                                                 "paired":paired(full,restricted)}
    touch = pd.DataFrame(touch)
    metrics["changed_lists"] = {s:int(touch[s].sum()) for s in touch if s!=idcol}
    path = OUT/f"{a.label}_comparison"
    pd.concat(ranks.values()).to_parquet(path.with_suffix(".parquet"),index=False)
    path.with_suffix(".json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics),flush=True)

if __name__ == "__main__":
    main()

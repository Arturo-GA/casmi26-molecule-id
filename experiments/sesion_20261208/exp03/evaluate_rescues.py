"""Score frozen blind baseline and conjugate predictions using the CASMI identity metric."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(r"C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id")
sys.path.insert(0, str(REPO / "tools"))
from metric_key import metric_key

key = lru_cache(maxsize=None)(metric_key)


def read_frame(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".json":
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return pd.read_csv(path, keep_default_na=False)


def read_candidates(path):
    if path.suffix!=".jsonl":
        return read_frame(path)
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            for arm,part in record["arms"].items():
                rows.extend((record["molecule_id"],arm,c["rank"],c["smiles"]) for c in part["candidates"])
    return pd.DataFrame(rows,columns=["molecule_id","arm","rank","smiles"])


def combine(original, new, rule, unique_leader=True):
    if not new:
        return original
    retained = original[:25-len(new)]
    if rule == "tail" or not unique_leader:
        return retained + new
    return retained[:4] + new[:1] + retained[4:] + new[1:]


def rank(candidates, truth):
    return candidates.index(truth) + 1 if truth in candidates else 0


def bootstrap(values):
    rng = np.random.default_rng(20261207)
    draws = rng.choice(values, size=(5000,len(values)), replace=True).mean(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def summarize(rows):
    orig = rows.original_rank
    after = rows.final_rank
    rr_orig = 1 / orig.where(orig > 0, np.inf)
    rr_after = 1 / after.where(after > 0, np.inf)
    delta = (rr_after - rr_orig).to_numpy()
    return dict(identities=len(rows), original_hits=int((orig>0).sum()), original_misses=int((orig==0).sum()),
                changed_lists=int(rows.insertions.gt(0).sum()), rescued=int(((orig==0)&(after>0)).sum()),
                lost=int(((orig>0)&(after==0)).sum()), original_top1=int((orig==1).sum()),
                final_top1=int((after==1).sum()), original_mrr=float(rr_orig.mean()),
                final_mrr=float(rr_after.mean()), delta_mrr=float(delta.mean()), paired_ci95=bootstrap(delta))


def evaluate(labels, base, predictions, arms):
    labels = labels[["molecule_id","truth_metric_key"]].drop_duplicates()
    if labels.molecule_id.duplicated().any() or labels.truth_metric_key.duplicated().any():
        raise ValueError("Each canonical identity must have exactly one anonymous query")
    if base.molecule_id.duplicated().any() or set(base.molecule_id) != set(labels.molecule_id):
        raise ValueError("Baseline must cover every frozen query exactly once")
    if not set(predictions.molecule_id).issubset(set(base.molecule_id)):
        raise ValueError("Unexpected prediction ID")
    if not set(predictions.arm).issubset(arms):
        raise ValueError("Unrecognized prediction arm")
    groups = {k:list(g.sort_values("rank",kind="stable").groupby("rank",sort=True))
              for k,g in predictions.groupby(["molecule_id","arm"])}
    original_smiles = dict(zip(base.molecule_id,base.smiles,strict=True))
    records = []
    for row in labels.itertuples(index=False):
        original = [key(s.strip()) for s in original_smiles[row.molecule_id].split(";") if s.strip()]
        if len(original)>25:
            raise ValueError("Baseline exceeds submission limit")
        for arm in arms:
            new = []
            unique_leader = False
            for proposal_rank,group in groups.get((row.molecule_id,arm),[]):
                if proposal_rank > 25:
                    break
                identities = {key(smiles) for smiles in group.smiles}
                if None in identities:
                    raise ValueError("Unreadable generated structure")
                added = sorted(identities.difference(original,new))
                if len(added) > 3-len(new):
                    break
                if not new and added:
                    unique_leader = len(added)==1
                new.extend(added)
                if len(new)==3:
                    break
            for rule in ("tail","fifth"):
                updated = combine(original,new,rule,unique_leader)
                records.append(dict(molecule_id=row.molecule_id,truth_metric_key=row.truth_metric_key,
                    arm=arm,rule=rule,original_rank=rank(original,row.truth_metric_key),
                    final_rank=rank(updated,row.truth_metric_key),insertions=len(new),
                    new_keys=";".join(new),final_keys=";".join(k or "" for k in updated)))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels","base","predictions","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["dual","shuffled_b"])
    args = parser.parse_args()
    labels = read_frame(args.labels)
    original = read_frame(args.base)
    candidates = read_candidates(args.predictions)
    ranks = evaluate(labels,original,candidates,args.arms)
    results = {arm:{rule:summarize(rows) for rule,rows in part.groupby("rule")}
               for arm,part in ranks.groupby("arm")}
    args.out.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(args.out/"paired_ranks.csv",index=False)
    (args.out/"metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False), encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()

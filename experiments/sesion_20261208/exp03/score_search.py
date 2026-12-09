"""Evaluate frozen predictions independent of any ranked baseline or integration."""
import argparse
import json
from pathlib import Path
import pandas as pd

from evaluate_rescues import key,read_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("labels","run","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    args = parser.parse_args()
    labels = read_frame(args.labels).set_index("molecule_id")
    assert labels.index.is_unique and labels.truth_metric_key.is_unique
    rows = []
    with (args.run / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            query = json.loads(line)
            qid = query["molecule_id"]
            lab = labels.loc[qid]
            truth = lab.truth_metric_key
            for arm,data in query["arms"].items():
                ranked = {}
                for cand in data["candidates"]:
                    k = key(cand["smiles"])
                    assert k is not None
                    ranked[k] = max(ranked.get(k,0),cand["score"])
                score = ranked.get(truth)
                low = 1+sum(s>score for s in ranked.values()) if score is not None else 0
                high = sum(s>=score for s in ranked.values()) if score is not None else 0
                rows.append(dict(molecule_id=qid,truth_metric_key=truth,arm=arm,status=data["status"],
                    stratum=lab.get("family",lab.get("source","external")),candidate_keys=len(ranked),
                    truth=score is not None,best_tied_rank=low,worst_tied_rank=high,**data["gates"]))
    frame = pd.DataFrame(rows)
    assert set(frame.molecule_id)==set(labels.index) and all(frame.groupby("arm").size()==len(labels))
    def stats(g):
        return dict(queries=len(g),emitted=int(g.candidate_keys.gt(0).sum()),exact_any=int(g.truth.sum()),
                    exact_top3_unambiguous=int(g.worst_tied_rank.between(1,3).sum()),
                    exact_top25_unambiguous=int(g.worst_tied_rank.between(1,25).sum()),
                    exact_top25_including_ties=int(g.best_tied_rank.between(1,25).sum()))
    summary = {}
    for arm,group in frame.groupby("arm"):
        summary[arm] = {"all":stats(group), "by_source":{k:stats(g) for k,g in group.groupby("stratum")}}
    args.out.mkdir(exist_ok=True,parents=True)
    frame.to_csv(args.out/"standalone_per_query.csv",index=False)
    (args.out/"standalone.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()

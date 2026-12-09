"""Evaluate fixed confidence policies against each fully verified 0.531 replay."""
import argparse
import json
import sys

import pandas as pd

from calibrate import HERE, ROOT, PANELS, digest

sys.path.insert(0, str(ROOT / "exp03"))
from evaluate_rescues import key, rank, summarize

BASE = {"rypar": "exp03/base531/results", "ciead": "exp03/base531/ciead/results",
        "myco": "exp07/base531/results"}


def one_winner(rows, cutoff):
    if rows.empty or rows.iloc[0].value < cutoff:
        return None
    if len(rows) > 1 and rows.iloc[0].value == rows.iloc[1].value:
        return None
    return rows.iloc[0].metric_key


def evaluate(panel):
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    predictions = HERE / f"{panel}_blind.parquet"
    replay = ROOT / BASE[panel] / "replay_ranked.csv"
    audit = json.loads((replay.parent / "replay_audit.json").read_bytes())
    if (digest(predictions) != freeze["artifacts"][predictions.name] or digest(replay) != audit["final_sha"]
            or digest(PANELS[panel] / "blind/casmi_blind_panel.parquet") != audit["query_sha"]):
        raise ValueError("Invalid panel or freeze")
    base = pd.read_csv(replay, dtype=str, keep_default_na=False)
    gold = pd.read_json(PANELS[panel] / "labels.json").set_index("molecule_id")
    pred = pd.read_parquet(predictions)
    assert base.molecule_id.is_unique and set(base.molecule_id) == set(gold.index)
    records = []
    for arm in ["p", "permuted"]:
        scores = pred.rename(columns={arm: "value"}).sort_values("value", ascending=False)
        groups = dict(tuple(scores.groupby("molecule_id")))
        empty = scores.head(0)
        for mid, smiles in base.itertuples(index=False):
            original = [key(s.strip()) for s in smiles.split(";") if s.strip()]
            assert None not in original and 0 < len(original) <= 25
            before = rank(original, gold.at[mid, "truth_metric_key"])
            rows = groups.get(mid, empty)
            leader = one_winner(rows, 0.60)
            for mode in ["head", "fifth", "both"]:
                final = original.copy()
                if mode in ("head", "both") and leader:
                    final = ([leader] + [k for k in final if k != leader])[:25]
                if mode in ("fifth", "both"):
                    addition = one_winner(rows[~rows.metric_key.isin(set(original) | set(final))], 0.20)
                    if addition:
                        final = (final[:4] + [addition] + final[4:])[:25]
                records.append(dict(molecule_id=mid, name=gold.at[mid, "name"], arm=arm, mode=mode,
                                    original_rank=before, final_rank=rank(final, gold.at[mid, "truth_metric_key"]),
                                    insertions=int(final != original)))
    pairs = pd.DataFrame(records)
    report = {}
    for (arm, mode), subset in pairs.groupby(["arm", "mode"]):
        metrics = summarize(subset)
        metrics.update(leaders_gained=int((subset.original_rank.ne(1) & subset.final_rank.eq(1)).sum()),
                       leaders_lost=int((subset.original_rank.eq(1) & subset.final_rank.ne(1)).sum()))
        report.setdefault(arm, {})[mode] = metrics
    pairs.to_csv(HERE / f"{panel}_pairs.csv", index=False)
    (HERE / f"{panel}_score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(panel, json.dumps(report["p"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", choices=PANELS, nargs="+")
    for item in parser.parse_args().panels:
        evaluate(item)

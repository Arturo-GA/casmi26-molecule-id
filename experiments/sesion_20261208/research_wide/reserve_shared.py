"""Test one bounded tail slot for a candidate omitted despite both original engines."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

from coverage_trace import PANELS, ROOT, heavy_composition, load_json, sha256


def ranked(candidates, metric_key):
    out = {}
    for rank, smiles in enumerate(candidates, 1):
        value = metric_key(smiles)
        if value and value not in out:
            out[value] = (rank, smiles)
    return out


def choose(main, second, used):
    common = (main.keys() & second.keys()) - used
    if not common:
        return None
    # RRF's common smoothing constant. Keep the selection independent of truth.
    def order(key):
        rank1, rank2 = main[key][0], second[key][0]
        return (-(1 / (60 + rank1) + 1 / (60 + rank2)), key)

    key = min(common, key=order)
    return {"key": key, "smiles": main[key][1], "engine1_rank": main[key][0], "engine2_rank": second[key][0],
            "shared_omissions": len(common)}


def predict(baseline, e004, metric_key):
    decisions = {}
    for row in baseline.itertuples():
        qid = row.molecule_id
        original = row.smiles.split(";")
        used = {metric_key(s) for s in original}
        main = ranked(e004["base_tail"].get(qid, ()), metric_key)
        record = e004["engine2"].get(qid, ())
        second = ranked(record.get("smiles", ()) if isinstance(record, dict) else record, metric_key)
        candidate = choose(main, second, used)
        if candidate:
            decisions[qid] = candidate
    return decisions


def evaluate(baseline, labels, decisions, metric_key):
    label_by_id = {row["molecule_id"]: row for row in labels}
    before, after = [], []
    counts = Counter()
    for row in baseline.itertuples():
        label = label_by_id[row.molecule_id]
        truth = label["truth_metric_key"]
        composition = heavy_composition(label["smiles"])
        original = row.smiles.split(";")[:25]
        change = decisions.get(row.molecule_id)
        changed = original[:24] + [change["smiles"]] if change else original
        ranks = [next((idx for idx, smiles in enumerate(rows, 1)
                       if heavy_composition(smiles) == composition and metric_key(smiles) == truth), None)
                 for rows in (original, changed)]
        before.append(0 if ranks[0] is None else 1 / ranks[0])
        after.append(0 if ranks[1] is None else 1 / ranks[1])
        if change:
            counts["edits"] += 1
            counts["rescued"] += ranks[0] is None and ranks[1] is not None
            counts["lost"] += ranks[0] is not None and ranks[1] is None
            counts["before_top1"] += ranks[0] == 1
            counts["after_top1"] += ranks[1] == 1
    return {"n": len(baseline), "counts": dict(counts), "mrr_before": np.mean(before),
            "mrr_after": np.mean(after), "delta_mrr": np.mean(np.array(after) - before)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--historical-repo", type=Path, required=True)
    parser.add_argument("--arm", choices=("e004", "runtime_expanded"), default="e004")
    args = parser.parse_args()
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Use the official-metric RDKit")
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key as key

    metric_key = lru_cache(None)(key)
    panel, replay, n = PANELS[args.panel]
    e004_path = replay / "e004_candidate_inputs.json"
    e004_hash = sha256(e004_path)
    if load_json(replay / "e004_verification.json")["hashes"][e004_path.name] != e004_hash:
        raise ValueError("E004 receipt mismatch")
    base_path = replay / "replay_ranked.csv"
    get_receipt = load_json(replay / "replay_audit.json")
    if sha256(base_path) != get_receipt["final_sha"]:
        raise ValueError("0.531 replay hash mismatch")
    baseline = pd.read_csv(base_path, keep_default_na=False, dtype=str)
    if len(baseline) != n or baseline.molecule_id.nunique() != n:
        raise ValueError("Wrong blind panel shape")
    lane = load_json(e004_path)
    raw_sources = {}
    if args.arm == "runtime_expanded":
        for stage, filename in (("base_tail", "replay_engine1_prephysical.json"), ("engine2", "eng_lists.json")):
            path = replay / filename
            raw_sources[stage] = {"path": filename, "sha256_local": sha256(path), "externally_pinned": False}
            lane[stage] = {qid: arc["smiles"] for qid, arc in load_json(path).items()}
    decisions = predict(baseline, lane, metric_key)
    output = ROOT / "research_wide" / args.panel
    output.mkdir(exist_ok=True)
    freeze = {"panel": args.panel, "arm": args.arm,
              "rule": "one tail slot, highest E1+E2 RRF k=60, remaining ranks protected",
              "baseline_sha256": get_receipt["final_sha"], "candidate_source_sha256": e004_hash,
              "raw_sources": raw_sources, "decisions": decisions}
    output_stem = "engine_agreement" if args.arm == "e004" else "engine_agreement_runtime_expanded"
    raw = (json.dumps(freeze, indent=2) + "\n").encode("utf-8")
    (output / f"{output_stem}_predictions.json").write_bytes(raw)
    labels = load_json(panel / "labels.json")
    if {row["molecule_id"] for row in labels} != set(baseline.molecule_id):
        raise ValueError("Wrong official-metric panel label set")
    result = {"predictions_sha256": hashlib.sha256(raw).hexdigest(), **evaluate(baseline, labels, decisions, metric_key)}
    (output / f"{output_stem}_score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

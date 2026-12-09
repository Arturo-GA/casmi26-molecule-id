"""Measure frozen Exp19 rank-one promotions on verified blind .531 replays."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from prepare import HERE, PANELS, ROOT, RUN, digest, load_json, write_json
from score_blind import BLIND, HISTORY, canonical

sys.path.insert(0, str(ROOT / "exp09"))
from score_promotions import measure

BASE = {
    "rypar": ROOT / "exp03/base531/results",
    "ciead": ROOT / "exp03/base531/ciead/results",
    "myco": ROOT / "exp07/base531/results",
}


def verify_blind(panel, freeze):
    stamp = freeze["panels"][panel]
    for name, expected in stamp["files"].items():
        if digest(BLIND / panel / name) != expected:
            raise ValueError(f"Changed frozen blind output {name}")
    history = HISTORY / f"{panel}_all_proposals.parquet"
    if digest(history) != stamp["historical_source_sha256"]:
        raise ValueError(f"Changed historical proposal arm in {panel}")
    return history


def verified_baseline(panel):
    base_path = BASE[panel] / "replay_ranked.csv"
    audit = load_json(BASE[panel] / "replay_audit.json")
    blind_path = PANELS[panel] / "blind/casmi_blind_panel.parquet"
    if digest(base_path) != audit["final_sha"] or digest(blind_path) != audit["query_sha"]:
        raise ValueError(f"Unverified .531 replay for {panel}")
    base = pd.read_csv(base_path, keep_default_na=False, dtype=str)
    if list(base) != ["molecule_id", "smiles"] or not base.molecule_id.is_unique:
        raise ValueError(f"Unexpected replay rows for {panel}")
    return base, audit


def predict_and_score(base, labels, proposed):
    if not proposed.keys() <= labels.keys() or None in proposed.values():
        raise ValueError("Unexpected ID or proposed structure")
    pairs, metrics = measure(base, labels, proposed)
    metrics.update(agreements=len(proposed), exact_agreements=sum(k == labels[mid] for mid, k in proposed.items()))
    return pairs, metrics


def evaluate(panel):
    freeze_path = BLIND / "prediction_freeze.json"
    freeze = load_json(freeze_path)
    checks = {
        RUN / "analysis_freeze.json": freeze["analysis_sha256"],
        RUN / "inference_freeze.json": freeze["inference_sha256"],
        RUN / "simulation_receipt.json": freeze["simulation_sha256"],
        HERE / "score_blind.py": freeze["scoring_sha256"],
        HERE / "protocol.json": freeze["protocol_sha256"],
    }
    if any(digest(path) != expected for path, expected in checks.items()):
        raise ValueError("Blind freeze inputs have changed")
    plan = load_json(RUN / "analysis_freeze.json")
    if any(digest(ROOT / path) != expected for path, expected in plan["files"].items()):
        raise ValueError("The prespecified evaluator or an analysis dependency changed")
    history_path = verify_blind(panel, freeze)
    base, replay = verified_baseline(panel)
    label_path = PANELS[panel] / "labels.json"
    label_frame = pd.read_json(label_path)
    if not label_frame.molecule_id.is_unique or not label_frame.truth_metric_key.is_unique:
        raise ValueError(f"Repeated labels in {panel}")
    labels = label_frame.set_index("molecule_id").truth_metric_key.to_dict()
    if set(base.molecule_id) != set(labels):
        raise ValueError(f"Replay and labels reference different queries in {panel}")
    fresh = {mid: canonical(smiles) for mid, smiles in load_json(BLIND / panel / "proposals.json").items()}
    past = pd.read_parquet(history_path)
    historical = {r.molecule_id: canonical(r.smiles) for r in past[past.arm.eq("agreement")].itertuples()}
    groups = {"full": set(labels)}
    if panel == "rypar":
        qc = load_json(PANELS[panel] / "label_qc.json")
        if qc["blind_panel_sha256"] != replay["query_sha"]:
            raise ValueError("Rypar label QC refers to a different panel")
        groups["label_qc"] = set(labels).difference(r["molecule_id"] for r in qc["exclude_from_sensitivity"])
    destination = HERE / "results" / panel
    destination.mkdir(parents=True, exist_ok=True)
    result = dict(blind=freeze["panels"][panel], baseline_sha256=replay["final_sha"],
                  labels_sha256=digest(label_path), prediction_freeze_sha256=digest(freeze_path), analysis={})
    for cohort, included in groups.items():
        result["analysis"][cohort] = {}
        target = {mid: labels[mid] for mid in included}
        for arm, proposed in (("fresh", fresh), ("historical", historical)):
            pairs, metrics = predict_and_score(base[base.molecule_id.isin(included)], target,
                                              {mid: k for mid, k in proposed.items() if mid in included})
            pairs.to_csv(destination / f"{cohort}_{arm}_paired.csv", index=False)
            result["analysis"][cohort][arm] = metrics
    write_json(destination / "summary.json", result)
    print(panel, json.dumps(result["analysis"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    evaluate(parser.parse_args().panel)

"""Score both frozen decoder outputs against independent panels and the verified baseline."""
import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import rdBase

from freeze import HERE, digest

ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03"))
from evaluate_rescues import evaluate, key, summarize

PANELS = {"rypar": ("exp03/panel", "exp03/base531/results"),
          "ciead": ("exp03/panel/ciead", "exp03/base531/ciead/results"),
          "myco": ("exp07/myco_panel", "exp07/base531/results")}


def predictions(folder, freeze):
    tables = []
    models = set()
    identity = {item["mid"]: item["formula"] for item in freeze["groups"]}
    for arm in ("real", "control"):
        path = folder / f"pilot_{arm}_predictions.jsonl"
        receipt = json.loads(path.with_name(path.name + ".receipt.json").read_bytes())
        models.add(receipt["model"])
        if (receipt["input_sha256"] != freeze["arm_hashes"][arm] or receipt["output_sha256"] != digest(path)
                or receipt["samples"] != freeze["draws"] or receipt["posterior_profile"] != "mist_official"):
            raise ValueError(f"Checksum or sampling mismatch in {arm}")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(records) != len(identity) or {r["molecule_id"]: r["formula"] for r in records} != identity:
            raise ValueError("Decoder input rows or formulas do not match")
        for row in records:
            if len(row["candidate_safe"]) != freeze["draws"] or len(row["candidates"]) > 25:
                raise ValueError("Unexpected number of sequences or candidates")
            seen, start = set(), 1
            def order(c):
                return ("parent_key" in c, -c["frequency"], -c["posterior_similarity"])
            if row["candidates"] != sorted(row["candidates"], key=order):
                raise ValueError("Decoder order is inconsistent with source scores")
            for (repair, _, _), group in groupby(row["candidates"], key=order):
                members = []
                for c in group:
                    metric = key(c["smiles"])
                    if metric is None:
                        raise ValueError("Invalid generated SMILES")
                    if metric not in seen:
                        members.append((metric, c["smiles"]))
                        seen.add(metric)
                for metric, smiles in members:
                    tables.append((row["molecule_id"], arm, smiles, metric, start, start + len(members) - 1, repair))
                start += len(members)
    if len(models) != 1:
        raise ValueError("Unmatched real and donor models")
    return pd.DataFrame(tables, columns=["molecule_id", "arm", "smiles", "key", "rank", "rank_hi", "repair"]), models.pop()


def main(folder):
    assert rdBase.rdkitVersion == "2026.03.3"
    freeze = json.loads((HERE / "inputs_frozen.json").read_bytes())
    guesses, model = predictions(folder, freeze)
    report = {"model": model, "panels": {}}
    for panel, (source_path, replay_path) in PANELS.items():
        source, replay = ROOT / source_path, ROOT / replay_path
        ids = {row["mid"] for row in freeze["groups"] if row["panel"] == panel}
        gold = pd.read_json(source / "labels.json")
        gold = gold[gold.molecule_id.isin(ids)]
        assert len(gold) == len(ids) == freeze["queries_per_panel"]
        pred = guesses[guesses.molecule_id.isin(ids)]
        matches = pred.merge(gold[["molecule_id", "name", "truth_metric_key"]], on="molecule_id")
        matches = matches[matches.key.eq(matches.truth_metric_key)]
        windows = pd.read_csv(ROOT / "exp01/results/novel" / f"{panel}_window_truth.csv").set_index("molecule_id")
        misses = windows[windows.lotus_rank.isna() & windows.ice_rank.isna()].index
        matches.to_csv(folder / f"{panel}_exact.csv", index=False)
        result = {}
        for arm in ("real", "control"):
            hits = matches[matches.arm.eq(arm)]
            subset = pred[pred.arm.eq(arm)]
            result[arm] = {"queries": len(ids), "with_candidates": subset.molecule_id.nunique(),
                           "proposals": len(subset), "exact_top1": int(hits.rank_hi.eq(1).sum()),
                           "exact_top3": int(hits.rank_hi.le(3).sum()), "exact_top25": len(hits),
                           "direct_exact_top25": int((~hits.repair).sum()) if len(hits) else 0,
                           "exact_outside_both_windows": hits[hits.molecule_id.isin(misses)].name.tolist()}
        csv = replay / "replay_ranked.csv"
        if csv.is_file() and (replay / "replay_audit.json").is_file():
            receipt = json.loads((replay / "replay_audit.json").read_bytes())
            if digest(csv) != receipt["final_sha"] or digest(source / "blind/casmi_blind_panel.parquet") != receipt["query_sha"]:
                raise ValueError("Unverified replay")
            base = pd.read_csv(csv, dtype=str, keep_default_na=False)
            pairs = evaluate(gold, base[base.molecule_id.isin(ids)], pred, ["real", "control"])
            pairs = pairs[pairs.rule.eq("tail")]
            pairs.to_csv(folder / f"{panel}_against_base.csv", index=False)
            for arm, group in pairs.groupby("arm"):
                result[arm]["top3_to_tail"] = summarize(group)
        report["panels"][panel] = result
    (folder / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    main(p.parse_args().folder)

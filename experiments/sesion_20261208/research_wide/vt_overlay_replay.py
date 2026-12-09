"""Reproduce the virtual-tier merge and isolate the displacement caused by its fill block."""

import argparse
import ast
import base64
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from coverage_trace import PANELS, ROOT, first_rank, load_json, sha256


def merge_source():
    source = ROOT / "baseline/kaggle_v1/source_decoded/cell_34.py"
    cells = list(ast.parse(source.read_text(encoding="utf-8-sig")).body)
    assignments = {node.targets[0].id: node.value for node in cells if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name)}
    files = ast.literal_eval(assignments["_VT_FILES"])
    rule = ast.literal_eval(assignments["VT_RULE"])
    text = base64.b64decode(files["vt_core.py"], validate=True).decode("utf-8")
    merge = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "merge")
    namespace = {}
    exec(compile(ast.Module(body=[merge], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["merge"], rule, sha256(source)


def get_lists(path):
    f = pd.read_csv(path, dtype=str, keep_default_na=False)
    if f.molecule_id.nunique() != len(f):
        raise ValueError(f"Duplicate query identity in {path}")
    return dict(zip(f.molecule_id, f.smiles.str.split(";")))


def eligible_queries(paneldir, folder, before):
    evidence = pd.read_parquet(folder / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    library = evidence.groupby("molecule_id").library_max.max()
    pre_extlib = get_lists(folder / "submission_pre_apex_extlib.csv")
    uniq = folder / "submission_pre_uniq.csv"
    if not uniq.is_file():
        # UNIQ emits its snapshot only when it changes a list. NPX is next.
        provenance = load_json(folder / "vt_provenance.json")
        log = folder / provenance["log_artifact"]
        if sha256(log) != provenance["log_sha256"]:
            raise ValueError("Unverified execution log for the unchanged UNIQ stage")
        reports = [json.loads(event["data"].partition("[uniq] ")[2]) for event in load_json(log)
                   if event.get("data", "").startswith("[uniq] ")]
        if len(reports) != 1 or reports[0]["status"] != "applied" or reports[0]["changed_lists"] != 0:
            raise ValueError("Cannot reconstruct the UNIQ input")
        uniq = folder / "submission_pre_npx.csv"
    pre_uniq = get_lists(uniq)
    scans = pd.read_parquet(paneldir / "blind/casmi_blind_panel.parquet", columns=["molecule_id", "ionization_mode"])
    scans["positive"] = scans.ionization_mode.str.lower().str.startswith("pos")
    positive = scans.groupby("molecule_id").positive.all()
    restpos = {mid for mid, candidates in before.items() if not library.get(mid, 0.0) >= 0.825
               and pre_extlib.get(mid, candidates)[0] == pre_uniq.get(mid, candidates)[0] and positive.get(mid, False)}
    return set(before) - restpos, uniq.name


def compare(before, after):
    counts = Counter()
    for mid, rank in before.items():
        final = after[mid]
        counts["base_top1"] += rank == 1
        counts["final_top1"] += final == 1
        counts["rescued"] += rank is None and final is not None
        counts["lost"] += rank is not None and final is None
    a = np.array([0 if rank is None else 1 / rank for rank in before.values()])
    b = np.array([0 if after[mid] is None else 1 / after[mid] for mid in before])
    counts.update({"wins": int((b > a).sum()), "losses": int((b < a).sum())})
    return {"n": len(before), "mrr_before": a.mean(), "mrr_after": b.mean(), "delta": (b - a).mean(), **counts}


def fill_at_end(tower, raw, rule, merge):
    merged = merge(tower, raw, {**rule, "fill": [], "pmin": 2})
    pinned = set(raw.get("tower_keys") or ())
    count = rule["fill"][1]
    new = [s for s, key in zip(raw["smiles"], raw["keys"]) if key not in pinned][:count]
    tail = [smiles for smiles in new if smiles not in merged]
    return merged[:25 - len(tail)] + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--historical-repo", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key

    key = lru_cache(None)(metric_key)
    paneldir, folder, n = PANELS[args.panel]
    merge, native, source_hash = merge_source()
    if native["strat"] != "notrestpos" or not native["cmp1"]:
        raise ValueError("Original virtual-tier stratum changed")
    before = get_lists(folder / "submission_before_vt.csv")
    after = get_lists(folder / "submission_before_agree.csv")
    raw = load_json(folder / "vt_lists.json")
    if len(before) != n or set(before) != set(after):
        raise ValueError("VT snapshots are not the full panel")
    eligible, uniq_snapshot = eligible_queries(paneldir, folder, before)
    arms = {"native": native, "skip_fill": {**native, "fill": []},
            "skip_fill_keep_first": {**native, "fill": [], "pmin": 2}}
    predictions = {name: {mid: merge(tower, raw[mid], rule) if mid in eligible and mid in raw else tower
                          for mid, tower in before.items()} for name, rule in arms.items()}
    predictions["fill_at_end_keep_first"] = {
        mid: fill_at_end(tower, raw[mid], native, merge) if mid in eligible and mid in raw else tower
        for mid, tower in before.items()
    }
    mismatches = sum(predictions["native"][mid] != candidates for mid, candidates in after.items())
    if mismatches:
        raise ValueError(f"The replay did not reproduce {mismatches} native VT lists")
    output = ROOT / "research_wide" / args.panel
    output.mkdir(exist_ok=True)
    path = output / "vt_merge_predictions.json"
    path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    labels = {row["molecule_id"]: row for row in load_json(paneldir / "labels.json")}
    original_ranks = {mid: first_rank(candidates, labels[mid], key) for mid, candidates in before.items()}
    ranked = {name: {mid: first_rank(candidates, labels[mid], key) for mid, candidates in out.items()}
              for name, out in predictions.items()}
    result = {"source_sha256": source_hash, "predictions_sha256": sha256(path), "eligible": len(eligible),
              "uniq_input_snapshot": uniq_snapshot, "uniq_input_sha256": sha256(folder / uniq_snapshot),
              "verified_native_exact_rows": len(after), "raw_input_sha256": sha256(folder / "vt_lists.json"),
              "scores": {name: compare(original_ranks, ranks) for name, ranks in ranked.items()},
              "rescue_identities": {name: [labels[mid]["name"] for mid, rank in ranks.items() if rank and not original_ranks[mid]]
                                    for name, ranks in ranked.items()}}
    (output / "vt_merge_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

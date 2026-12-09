"""Evaluate committed KP-only and cross-study shortlist files against CASMI."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exp05"))
from evaluate import digest, rank_eval, standalone
from rank import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True)
    for name in ("blind", "labels", "frozen", "metric-tools", "lotus", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.metric_tools))
    from metric_key import metric_key
    metric = lru_cache(maxsize=50000)(metric_key)
    hashes = json.loads((args.frozen / "summary.json").read_text(encoding="utf-8"))["hashes"]
    for filename in ("candidate_windows.jsonl", "coverage.jsonl"):
        if digest(args.frozen / filename) != hashes[filename]:
            raise ValueError(f"Frozen checksum changed for {filename}")

    args.out.mkdir(parents=True, exist_ok=True)
    candidate_subset = args.out / "candidates_for_panel.jsonl"
    selected = [line for line in (args.frozen / "candidate_windows.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(line)["panel"] == args.panel]
    candidate_subset.write_text("".join(line + "\n" for line in selected), encoding="utf-8")
    report = standalone(candidate_subset, args.labels, args.lotus, metric)
    report["panel"] = args.panel
    report["shortlist_sha256"] = hashes["candidate_windows.jsonl"]
    (args.out / "standalone.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.baseline:
        predictions = args.out / "predictions"
        run(args.panel, args.blind, args.frozen / "coverage.jsonl", args.lotus, args.lotus,
            args.baseline, args.metric_tools, predictions)
        outcome = rank_eval(args.labels, args.baseline, predictions, metric, candidate_subset)
        (args.out / "against_531.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    brief = [{k: row[k] for k in ("target_name", "inferred_genus", "arm", "exact_window_hit", "tied_positions")}
             for row in report["per_query"]]
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

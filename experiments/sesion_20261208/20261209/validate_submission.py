"""Validate a candidate submission.csv against the 0.531 control output on the visible test.

usage: validate_submission.py CANDIDATE.csv [--control CONTROL.csv] [--mode tail|head|any]
  tail: first place unchanged in every row and only positions >= 23 may differ
  head: list membership unchanged except for tail additions; reports first-place changes
"""
import argparse, csv, json, sys
from pathlib import Path

DEFAULT_CONTROL = Path(r"C:\Users\MSI\Documents\KAGGLE\CASMI\baseline\kaggle_v1_outputs\submission.csv")


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--control", default=str(DEFAULT_CONTROL))
    ap.add_argument("--mode", default="any", choices=["tail", "head", "any"])
    a = ap.parse_args()
    h, rows = load(a.candidate)
    hc, crow = load(a.control)
    problems = []
    if h != ["molecule_id", "smiles"]:
        problems.append(f"header {h}")
    ids = [r[0] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate molecule_id")
    ctrl = {r[0]: r[1].split(";") for r in crow}
    if set(ids) != set(ctrl):
        problems.append(f"id set differs from control ({len(ids)} vs {len(ctrl)})")
    stats = dict(rows=len(rows), changed_rows=0, first_place_changed=0, earliest_changed_position=None,
                 max_len=0, empty_entries=0, dup_in_row=0, set_changed_rows=0)
    for mid, s in rows:
        lst = s.split(";")
        stats["max_len"] = max(stats["max_len"], len(lst))
        if len(lst) > 25:
            problems.append(f"{mid} has {len(lst)} > 25")
        if any(not x.strip() for x in lst) or s.strip() == "":
            stats["empty_entries"] += 1
        if len(lst) != len(set(lst)):
            stats["dup_in_row"] += 1
        c = ctrl.get(mid, [])
        if lst != c:
            stats["changed_rows"] += 1
            if lst[:1] != c[:1]:
                stats["first_place_changed"] += 1
            diff = [i + 1 for i in range(max(len(lst), len(c))) if i >= len(lst) or i >= len(c) or lst[i] != c[i]]
            e = stats["earliest_changed_position"]
            stats["earliest_changed_position"] = min(diff) if e is None else min(e, min(diff))
            if set(lst) != set(c):
                stats["set_changed_rows"] += 1
    if stats["empty_entries"]:
        problems.append("empty smiles entries")
    if stats["dup_in_row"]:
        problems.append("duplicate smiles inside a row")
    if a.mode == "tail" and (stats["first_place_changed"] or (stats["earliest_changed_position"] or 99) < 23):
        problems.append("tail-only violated: change before position 23")
    stats["problems"] = problems
    stats["ok"] = not problems
    print(json.dumps(stats, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()

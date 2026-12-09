"""Summarize paired effects of tree linkage on the same-formula stratum."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rr25(rank):
    return 1 / rank if 1 <= rank <= 25 else 0.0


def compare(rows, control):
    tree = np.array([int(row["tree_rank"]) for row in rows])
    other = np.array([int(row[f"{control}_rank"]) for row in rows])
    gains = np.array([rr25(a) - rr25(b) for a, b in zip(tree, other, strict=True)])
    indices = np.random.default_rng(20261207).integers(0, len(rows), (10000, len(rows)))
    bootstrap = gains[indices].mean(axis=1)
    return dict(tree_minus_control_mrr25=float(gains.mean()),
                percentile_interval=[float(x) for x in np.percentile(bootstrap, [2.5, 97.5])],
                better=int(np.sum(tree < other)), equal=int(np.sum(tree == other)), worse=int(np.sum(tree > other)),
                gains_top1=int(np.sum((tree == 1) & (other != 1))),
                loses_top1=int(np.sum((tree != 1) & (other == 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["isomer_challenge"] == "True"]
    report = dict(identities=len(rows), resampling="10000 paired percentile bootstrap draws at query identity level",
                  **{name: compare(rows, name) for name in ("ms2", "flat", "permuted")} if rows else {})
    args.csv.with_suffix(".paired.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

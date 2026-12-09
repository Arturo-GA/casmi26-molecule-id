"""One offline PF1600 tail overlay for the official competition rerun."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from rdkit import rdBase

from pf_index import search
from rank import run


def ids(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        if table.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError(f"Unexpected submission columns in {path}")
        values = [row["molecule_id"] for row in table]
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicated IDs in {path}")
    return values


def apply(dataset, competition, baseline, protocol_sha256):
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected metric RDKit 2026.03.3, got {rdBase.rdkitVersion}")
    started = time.perf_counter()
    before = ids(baseline)
    if set(before) != set(ids(competition / "sample_submission.csv")):
        raise ValueError("Baseline and official sample IDs differ")
    with TemporaryDirectory(dir=baseline.parent, prefix="pf1600-work-") as directory:
        work = Path(directory)
        query = competition / "test.parquet"
        search(dataset, {"official": query}, work / "diagnostics", protocol_sha256)
        run("official", query, work / "diagnostics" / "coverage.jsonl", dataset / "lotus_structures.parquet",
            dataset, baseline, Path(__file__).parent, work / "ranking")
        result = work / "ranking" / "anchored_tail.csv"
        if ids(result) != before:
            raise ValueError("PF1600 overlay changed sample row order")
        summary = json.loads((work / "ranking" / "summary.json").read_text(encoding="utf-8"))
        if summary["counts"]["anchored"]["tail_changed"]:
            result.replace(baseline)
        print(f"PF1600 overlay: {len(before)} rows; "
              f"{summary['counts']['anchored']['tail_changed']} updates; {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--competition", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    apply(args.dataset, args.competition, args.baseline, args.protocol_sha256)

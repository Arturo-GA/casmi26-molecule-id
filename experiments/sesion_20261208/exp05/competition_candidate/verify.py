"""Verify indexed predictions and execute the offline overlay on a local fixture."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import pyarrow.parquet as pq

from occurrences import bound
from offline_apply import apply
from pf_index import digest, search


HERE = Path(__file__).resolve().parent
ARMS = ("genus", "shuffled", "anchored", "anchored_shuffled")


def read_rows(path):
    return {(row["panel"], row["molecule_id"]): row
            for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


def stable_hits(hits):
    return sorted((json.dumps(hit, sort_keys=True) for hit in hits))


def verify(dataset, panels, reference, reference_shortlist, replay_panel, out):
    started = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    index_result = search(dataset, panels, out)
    index_seconds = time.perf_counter() - started
    actual = read_rows(out / "coverage.jsonl")
    expected = {mid: row for mid, row in read_rows(reference).items() if mid[0] == replay_panel}
    if set(expected) != {mid for mid in actual if mid[0] == replay_panel}:
        raise ValueError("The replay panel IDs differ from the frozen evidence")
    for mid, previous in expected.items():
        current = actual[mid]
        for field in (*ARMS, "mass", "confirmed_mass"):
            if current[field] != previous[field]:
                raise ValueError(f"Indexed result for {mid} differs on {field}")
        if stable_hits(current["matches"]) != stable_hits(previous["matches"]):
            raise ValueError(f"Indexed reference peaks or match scores differ for {mid}")
    bound(dataset / "lotus_structures.parquet", out / "coverage.jsonl", panels, dataset,
          out / "lotus_bound.json", out / "candidate_windows.jsonl")
    old_candidates = reference_shortlist.read_text(encoding="utf-8").splitlines()
    new_candidates = [line for line in (out / "candidate_windows.jsonl").read_text(encoding="utf-8").splitlines()
                      if json.loads(line)["panel"] == replay_panel]
    if new_candidates != old_candidates:
        raise ValueError("Indexed replay candidate windows differ from the frozen shortlist")
    with TemporaryDirectory(prefix="pf-fixture-", dir=out) as temp:
        fixture = Path(temp)
        shutil.copyfile(panels[replay_panel], fixture / "test.parquet")
        ids = sorted(set(pq.read_table(fixture / "test.parquet", columns=["molecule_id"])["molecule_id"].to_pylist()))
        with (fixture / "sample_submission.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_id", "smiles"])
            writer.writerows((mid, "") for mid in ids)
        baseline = ["C" * n for n in range(1, 26)]
        submission = fixture / "submission.csv"
        with submission.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_id", "smiles"])
            writer.writerows((mid, ";".join(baseline)) for mid in ids)
        apply_started = time.perf_counter()
        apply(dataset, fixture, submission, index_result["protocol_sha256"])
        apply_seconds = time.perf_counter() - apply_started
        with submission.open(encoding="utf-8", newline="") as stream:
            output = list(csv.DictReader(stream))
        changed = {row["molecule_id"] for row in output if row["smiles"].split(";") != baseline}
        expected_changed = {json.loads(line)["molecule_id"] for line in old_candidates
                            if json.loads(line)["arm"] == "anchored" and json.loads(line)["candidates"]}
        if changed != expected_changed:
            raise ValueError("Offline overlay did not reproduce the frozen insertions")
        for row in output:
            current = row["smiles"].split(";")
            if len(current) != 25 or current[0:22] != baseline[0:22]:
                raise ValueError("The overlay changed positions outside the tail")
    report = dict(queries=len(actual), replay_rows=len(expected), per_query_evidence_identical=True,
                  candidate_windows_identical=True, shortlist_sha256=digest(out / "candidate_windows.jsonl"),
                  index_seconds=round(index_seconds, 2), offline_fixture_seconds=round(apply_seconds, 2),
                  integration_fixture_changed=len(changed),
                  panel_counts=index_result["panels"])
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-shortlist", type=Path, required=True)
    parser.add_argument("--replay-panel", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panels = {name: Path(path) for name, path in (value.split("=", 1) for value in args.queries)}
    verify(args.dataset, panels, args.reference, args.reference_shortlist, args.replay_panel, args.out)

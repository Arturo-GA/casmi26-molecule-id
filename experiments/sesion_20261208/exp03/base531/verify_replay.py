"""Verify the exported private replay and recover the initial Engine 1 list."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path

import pyarrow.parquet as pq


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_ranking(path, query_ids):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError(f"Unexpected ranking columns in {path.name}")
        rows = list(reader)
    ids = [row["molecule_id"] for row in rows]
    if len(ids) != len(query_ids) or set(ids) != query_ids:
        raise ValueError(f"Ranking does not match the blind query IDs in {path.name}")
    rankings = {
        row["molecule_id"]: row["smiles"].split(";") if row["smiles"] else [] for row in rows
    }
    if any(len(entries) > 25 or any(not s.strip() for s in entries) for entries in rankings.values()):
        raise ValueError(f"Invalid candidate list in {path.name}")
    return rankings


def write_virtual_tier_provenance(results, kernel, query_ids, audit):
    lists_path = results / "vt_lists.json"
    if not lists_path.is_file():
        return
    entries = read_json(lists_path)
    if not set(entries).issubset(query_ids) or any(
        not isinstance(entry.get("smiles"), list) for entry in entries.values()
    ):
        raise ValueError("Virtual-tier lists do not match the frozen query IDs")
    log_path = results / f"{kernel.split('/')[1]}.log"
    messages = [row.get("data", "").strip() for row in read_json(log_path)]
    expected = (
        f"EXTERNAL REPLAY COMPLETE {audit['molecules']} "
        f"{len(audit['empty_or_placeholder'])} {audit['final_sha']}"
    )
    if expected not in messages:
        raise ValueError("The run log does not corroborate the final ranking digest")
    write_json(results / "vt_provenance.json", {
        "kernel": kernel,
        "query_sha256": audit["query_sha"],
        "ranking_sha256": audit["final_sha"],
        "virtual_tier_artifact": lists_path.name,
        "virtual_tier_sha256": sha256(lists_path),
        "queries_with_lists": sum(bool(entry["smiles"]) for entry in entries.values()),
        "queries_in_artifact": len(entries),
        "log_artifact": log_path.name,
        "log_sha256": sha256(log_path),
        "log_lines": [message for message in messages if (
            message.startswith(("[vt] parent spectra:", "[vt] vt_runner done", "VT OVERLAY"))
            or message == expected
        )],
    })


def verify(results, panel, kernel):
    scans = pq.read_table(panel, columns=["molecule_id", "spectrum_id"])
    query_ids = set(scans["molecule_id"].to_pylist())
    audit = read_json(results / "replay_audit.json")
    ranking_path = results / "replay_ranked.csv"
    rankings = read_ranking(ranking_path, query_ids)
    before = read_ranking(results / "replay_before_rank1.csv", query_ids)
    receipt = read_json(results / "execution_receipt.json")
    if (
        audit["query_sha"] != sha256(panel)
        or audit["final_sha"] != sha256(ranking_path)
        or not audit["rerun"]
        or audit["competition_submission"]
        or not receipt["is_full_run"]
        or receipt["processed_molecules"] != len(query_ids)
        or audit["molecules"] != len(query_ids)
        or audit["spectra"] != len(scans)
        or audit["e160"]["status"] != "applied"
    ):
        raise ValueError("Replay receipt does not verify the full blind run")

    source_path = results / "e004_candidate_inputs.json"
    candidates = read_json(source_path)["base_tail"]
    source_digest = sha256(source_path)
    observer_path = results / "e004_verification.json"
    observer = read_json(observer_path)
    if (
        observer["hashes"][source_path.name] != source_digest
        or not observer["is_full_run"]
        or set(observer["processed_ids"]) != query_ids
    ):
        raise ValueError("Initial candidate export does not match the frozen observer receipt")
    if set(candidates) != query_ids or any(
        not isinstance(entries, list)
        or len(entries) > 60
        or any(not isinstance(s, str) or not s.strip() for s in entries)
        for entries in candidates.values()
    ):
        raise ValueError("Initial Engine 1 lists do not match the blind panel")

    output = results / "engine1_initial_verified.json"
    write_json(output, {mid: {"smiles": candidates[mid]} for mid in sorted(query_ids)})
    provenance = {
        "kernel": kernel,
        "upstream": audit["upstream"],
        "script_version_id": audit["script_version_id"],
        "query_sha256": audit["query_sha"],
        "source_artifact": source_path.name,
        "source_sha256": source_digest,
        "source_field": "base_tail",
        "stage": "Initial frozen Engine 1 ordered shortlist before physical re-ranking and P5 expansion",
        "observer_receipt_sha256": sha256(observer_path),
        "rows": len(candidates),
        "list_sizes": dict(sorted(Counter(map(len, candidates.values())).items())),
        "output_sha256": sha256(output),
    }
    write_json(results / "engine1_initial_provenance.json", provenance)
    write_virtual_tier_provenance(results, kernel, query_ids, audit)

    errors_by_artifact = {
        path.name: dict(Counter(item["error"] for item in read_json(path)))
        for path in sorted(results.glob("*.errors.json"))
    }
    print(json.dumps({
        "molecules": len(query_ids),
        "spectra": len(scans),
        "final_candidate_counts": dict(sorted(Counter(map(len, rankings.values())).items())),
        "fallback_placeholders": audit["empty_or_placeholder"],
        "lists_changed_at_c2a": sum(rankings[mid] != before[mid] for mid in query_ids),
        "engine1_initial_candidate_counts": provenance["list_sizes"],
        "neural_errors_by_artifact": errors_by_artifact,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("kernel")
    args = parser.parse_args()
    verify(args.results, args.panel, args.kernel)

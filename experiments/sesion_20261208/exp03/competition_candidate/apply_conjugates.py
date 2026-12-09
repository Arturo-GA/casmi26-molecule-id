"""Calculate original-inventory proposals and insert accepted ties at the end."""

import argparse
import csv
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from rdkit import rdBase

from chemistry import WATER, blocks
from metric_key import metric_key
from retrieve import recover
from spectra import read_queries, read_train


official_key = lru_cache(maxsize=50_000)(metric_key)


def tail_smiles(original, proposals):
    """Apply the frozen tail policy to one baseline row and sorted candidates."""
    baseline = original.split(";") if original else []
    if len(baseline) > 25:
        raise ValueError("Baseline contains more than 25 positions")
    if not proposals:
        return original
    known = {official_key(smiles) for smiles in baseline}
    added = []
    ranked = sorted(proposals, key=lambda item: (item["rank"], item["smiles"]))
    for rank, group in groupby(ranked, key=lambda item: item["rank"]):
        if rank > 25:
            break
        distinct = {}
        for item in group:
            smiles = item["smiles"]
            key = official_key(smiles)
            if key is None:
                raise ValueError("Generated structure is unreadable by the official metric")
            if key not in known:
                distinct.setdefault(key, smiles)
        if len(distinct) > 3 - len(added):
            break
        added.extend(distinct[key] for key in sorted(distinct))
        known.update(distinct)
        if len(added) == 3:
            break
    if not added:
        return original
    return ";".join(baseline[:25-len(added)] + added)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        table = csv.DictReader(file)
        if table.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError(f"Unexpected submission columns: {table.fieldnames}")
        rows = list(table)
    if len({row["molecule_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicated molecule_id in {path}")
    return rows


def update_submission(path, rows, proposals):
    applied = 0
    result = []
    for row in rows:
        mid, old = row["molecule_id"], row["smiles"]
        updated = tail_smiles(old, proposals.get(mid, ()))
        applied += (updated != old)
        result.append((mid, updated))
    if not applied:
        return applied
    line_ending = b"\n"
    with path.open("rb") as original:
        if original.readline().endswith(b"\r\n"):
            line_ending = b"\r\n"
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=".submission-", suffix=".tmp", delete=False) as stream:
            pending = Path(stream.name)
            writer = csv.writer(stream, lineterminator=line_ending.decode())
            writer.writerow(("molecule_id", "smiles"))
            writer.writerows(result)
        pending.replace(path)
    finally:
        if pending is not None and pending.exists():
            pending.unlink()
    return applied


def find_proposals(train, queries):
    original = blocks()
    inventory = [b for b in original if not b.name.endswith("-control")]
    masses = np.unique([view.mass - block.mass + WATER
                        for views in queries.values() for view in views if view.mass > 0
                        for block in inventory])
    if not len(masses):
        return {}
    index, refs = read_train(train, masses, {b.key for b in original}, set())
    result = {}
    for mid, views in queries.items():
        dual = recover(views, inventory, index, refs, {})["dual"]
        if dual["candidates"]:
            result[mid] = dual["candidates"]
    return result


def apply(competition, submission):
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected official RDKit 2026.03.3, got {rdBase.rdkitVersion}")
    rows = read_csv(submission)
    expected = {row["molecule_id"] for row in read_csv(competition / "sample_submission.csv")}
    if {row["molecule_id"] for row in rows} != expected:
        raise ValueError("Baseline submission IDs differ from sample_submission.csv")
    queries = read_queries(competition / "test.parquet")
    if set(queries) != expected:
        raise ValueError("Official test IDs differ from sample_submission.csv")
    proposals = find_proposals(competition / "train.parquet", queries)
    changed = update_submission(submission, rows, proposals)
    print(f"Conjugate tail: {len(queries)} queries, {len(proposals)} with hypotheses, {changed} rows updated", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args()
    apply(args.competition, args.submission)

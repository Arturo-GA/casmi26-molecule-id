"""Freeze strict agreements from global ISDB and freshly simulated ICEBERG."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

from prepare import (HERE, PANELS, ROOT, RUN, blind_queries, digest, load_json, metadata_catalogue,
                     write_json)

from metric_key import metric_key
from run import merge_profiles
from sim_core import Catalogue, rank_catalogue

sys.path.insert(0, str(ROOT / "exp01"))
from catalogues import load_lotus

canonical = lru_cache(maxsize=None)(metric_key)
HISTORY = ROOT / "exp01/results/novel"
INDEX = ROOT / "exp01/competition_candidate/isdb_manifest.json"
BLIND = RUN / "blind"
FIELDS = ["molecule_id", "smiles", "mode", "score"]


def load_profiles(freeze, simulations):
    merged = {}
    if simulations["inference_sha256"] != digest(RUN / "inference_freeze.json"):
        raise ValueError("Invalid simulation receipt")
    if set(simulations["batches"]) != set(freeze["batches"]):
        raise ValueError("The complete batch inventory is missing")
    for name, info in simulations["batches"].items():
        path = RUN / "profiles" / name
        if info["input_sha256"] != freeze["batches"][name]["sha256"] or digest(path) != info["profiles_sha256"]:
            raise ValueError(f"Profile hash mismatch for {name}")
        data = load_json(path)
        if set(merged).intersection(data):
            raise ValueError(f"Repeated SMILES in {name}")
        merged.update(data)
    if len(merged) != freeze["unique_smiles"]:
        raise ValueError("Unexpected number of predicted or attempted SMILES")
    return merged


def build_fresh_catalogue(meta, selection, profiles):
    used = sorted({row for panel in selection.values() for rows in panel.values() for row in rows})
    kept, offsets, masses, weights, failed = [], [0], [], [], {}
    for row in used:
        smiles = meta.smiles[row]
        triplet = profiles[smiles]
        if triplet is None:
            failed[row] = "missing_ce_triplet"
            continue
        if len(triplet) != 3 or any(
            len(mz) != len(it) or not len(mz) or not np.isfinite(mz).all() or not np.isfinite(it).all()
            or np.any(np.asarray(it) < 0) for mz, it in triplet
        ):
            failed[row] = "invalid_raw_profile"
            continue
        mz, weight = merge_profiles(triplet, float(meta.mass[row]))
        if not len(mz) or not np.isfinite(weight).all():
            failed[row] = "empty_or_invalid_merged_profile"
            continue
        if canonical(smiles) is None:
            failed[row] = "unreadable_metric_identity"
            continue
        kept.append(row)
        masses.append(mz)
        weights.append(weight)
        offsets.append(offsets[-1] + len(mz))
    if not kept:
        raise ValueError("No usable fresh profiles")
    cat = Catalogue(meta.mass[kept], [meta.smiles[i] for i in kept], np.asarray(offsets, dtype=np.int64),
                    np.concatenate(masses), np.concatenate(weights))
    return cat, failed


def rank_source(queries, cats):
    rows = []
    rank_catalogue(queries, cats, rows.append)
    return pd.DataFrame(rows, columns=FIELDS)


def by_identity(raw):
    # Same aggregation as the historical global ISDB before deduplicating metric keys.
    scores = raw.groupby(["molecule_id", "smiles", "mode"], as_index=False).score.max()
    scores = scores.groupby(["molecule_id", "smiles"], as_index=False).score.mean()
    scores["metric_key"] = scores.smiles.map(canonical)
    scores = scores.dropna(subset=["metric_key"]).sort_values(["score", "smiles"], ascending=[False, True], kind="stable")
    scores = scores.drop_duplicates(["molecule_id", "metric_key"]).copy()
    scores["rank_low"] = scores.groupby("molecule_id").score.rank(method="min", ascending=False).astype(int)
    scores["rank_high"] = scores.groupby("molecule_id").score.rank(method="max", ascending=False).astype(int)
    return scores.sort_values(["molecule_id", "rank_low", "metric_key"], kind="stable")


def leaders(scores):
    return scores[scores.rank_high.eq(1) & scores.score.gt(0)].set_index("molecule_id").to_dict("index")


def frozen_history(panel):
    path = HISTORY / f"{panel}_all_proposals.parquet"
    proposal = pd.read_parquet(path)
    proposal = proposal[proposal.arm.eq("agreement")]
    if not proposal.molecule_id.is_unique:
        raise ValueError(f"Duplicate historical agreements in {panel}")
    return path, {mid: canonical(smiles) for mid, smiles in zip(proposal.molecule_id, proposal.smiles, strict=True)}


def assess_panel(panel, freeze, selection, fresh, failed, isdb):
    queries, manifest = blind_queries(panel)
    if manifest["sha256"] != freeze["panels"][panel]["sha256"] or set(queries) != set(selection):
        raise ValueError(f"Panel or candidate selection changed in {panel}")
    losses = {mid: [row for row in rows if row in failed] for mid, rows in selection.items()}
    complete = {mid for mid, rows in selection.items() if rows and not losses[mid]}
    fresh_rows = rank_source({mid: query for mid, query in queries.items() if mid in complete}, {"pos": fresh})
    actual = fresh_rows.groupby("molecule_id").size().to_dict()
    if actual != {mid: len(selection[mid]) for mid in complete}:
        raise ValueError(f"Fresh ranker did not score all eligible candidate rows in {panel}")
    fresh_ranked = by_identity(fresh_rows)
    isdb_ranked = by_identity(rank_source(queries, isdb))
    fresh_leads, isdb_leads = leaders(fresh_ranked), leaders(isdb_ranked)
    history_path, historical = frozen_history(panel)
    proposals, records = {}, []
    for mid, (_, views) in queries.items():
        ice, lotus = fresh_leads.get(mid), isdb_leads.get(mid)
        if "pos" not in views:
            status = "no_positive_view"
        elif not selection[mid]:
            status = "no_covered_parents"
        elif losses[mid]:
            status = "incomplete_fresh_profiles"
        elif ice is None:
            status = "no_unique_fresh_leader"
        elif lotus is None:
            status = "no_unique_isdb_leader"
        elif ice["metric_key"] != lotus["metric_key"]:
            status = "leader_disagreement"
        else:
            status = "agreement"
            proposals[mid] = lotus["smiles"]
        records.append(dict(molecule_id=mid, status=status, eligible_rows=len(selection[mid]),
                            missing_rows=len(losses[mid]), failed_candidates=[
                                {"parent_row": row, "reason": failed[row]} for row in losses[mid]],
                            fresh_leader=ice["metric_key"] if ice else None,
                            fresh_score=float(ice["score"]) if ice else None,
                            isdb_leader=lotus["metric_key"] if lotus else None,
                            isdb_score=float(lotus["score"]) if lotus else None,
                            historical_agreement=historical.get(mid)))
    out = BLIND / panel
    write_json(out / "proposals.json", proposals)
    write_json(out / "query_decisions.json", records)
    fresh_ranked.to_parquet(out / "fresh_ranked.parquet", index=False)
    isdb_ranked.to_parquet(out / "isdb_ranked.parquet", index=False)
    matched = {mid for mid, smiles in proposals.items() if canonical(smiles) == historical.get(mid)}
    disagreement = set(proposals).intersection(historical).difference(matched)
    report = dict(status_counts=dict(sorted(Counter(r["status"] for r in records).items())),
                  complete_candidate_windows=len(complete), historical_agreements=len(historical),
                  same_proposal=len(matched), different_on_same_query=len(disagreement),
                  fresh_only_query=len(set(proposals) - historical.keys()),
                  historical_only_query=len(set(historical) - proposals.keys()),
                  historical_source_sha256=digest(history_path),
                  files={p.name: digest(p) for p in sorted(out.iterdir())})
    print(panel, report["status_counts"], flush=True)
    return report


def main():
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the official metric RDKit")
    if (BLIND / "prediction_freeze.json").exists():
        raise ValueError("Blind proposals are already frozen")
    plan_path = RUN / "analysis_freeze.json"
    plan = load_json(plan_path)
    if any(digest(ROOT / path) != value for path, value in plan["files"].items()):
        raise ValueError("The prespecified blind analysis has changed")
    freeze_path = RUN / "inference_freeze.json"
    simulation_path = RUN / "simulation_receipt.json"
    freeze = load_json(freeze_path)
    if freeze["selection_sha256"] != digest(RUN / "selection.json"):
        raise ValueError("Original window selection changed")
    meta = metadata_catalogue()
    selection = load_json(RUN / "selection.json")
    simulations = load_json(simulation_path)
    fresh, failed = build_fresh_catalogue(meta, selection, load_profiles(freeze, simulations))
    manifest = load_json(INDEX)["index_sha256"]
    sources = {name: sha for name, sha in manifest.items() if name.startswith(("lotus_pos/", "lotus_neg/"))}
    for name, sha in sources.items():
        if digest(ROOT / "exp01/data" / name) != sha:
            raise ValueError(f"ISDB index hash mismatch for {name}")
    isdb = {mode: load_lotus(mode) for mode in ("pos", "neg")}
    reports = {panel: assess_panel(panel, freeze, selection[panel], fresh, failed, isdb) for panel in PANELS}
    write_json(BLIND / "prediction_freeze.json", dict(
        inference_sha256=digest(freeze_path), simulation_sha256=digest(simulation_path),
        analysis_sha256=digest(plan_path),
        scoring_sha256=digest(Path(__file__)), protocol_sha256=digest(HERE / "protocol.json"),
        isdb_manifest_sha256=digest(INDEX), isdb_index_sha256=sources,
        failures_by_reason=dict(Counter(failed.values())), panels=reports))


if __name__ == "__main__":
    main()

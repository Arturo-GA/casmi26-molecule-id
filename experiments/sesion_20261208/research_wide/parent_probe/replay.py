"""Rank full parent-probe windows and compare independently with CASMI scorer v13."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from census import HERE, ROOT, LIBRARY, canonical, inputs, load_embedded, rank_or_zero, select_truth, sha
from simulate import PANELS, RUN, write


def required_profiles(records):
    needed = {c["smiles"] for row in records for c in row["products"].values()}
    freeze = json.loads((RUN / "freeze.json").read_bytes())
    for name, digest in freeze["hashes"].items():
        assert sha(ROOT / name) == digest
    used, profiles = {}, {}
    for name, batch_meta in freeze["batches"].items():
        src = RUN / "batches" / name
        assert sha(src) == batch_meta["input_sha256"]
        overlap = needed.intersection(json.loads(src.read_bytes()))
        if not overlap:
            continue
        path = RUN / "profiles" / name
        receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
        assert sha(path) == receipt["profile_sha256"] and batch_meta["input_sha256"] == receipt["input_sha256"]
        saved = json.loads(path.read_bytes())
        profiles.update({smiles: saved[smiles] for smiles in overlap})
        used[str(path.relative_to(HERE))] = receipt["profile_sha256"]
    assert set(profiles) == needed
    return profiles, used


def init_ranker():
    global DRIVER, POOL, KEY_CACHE
    DRIVER = load_embedded()
    POOL = set(k.decode() for k in np.load(LIBRARY / "pool_keys.npy"))
    KEY_CACHE = DRIVER.KeyCache()


def rank_query(task):
    r, scans, profiles = task
    qc = DRIVER.L.ps_consensus(scans[:DRIVER.Q_ROWS])
    assert (qc is not None) == r["has_consensus"]
    record = dict(qc=qc, cands=r["products"])
    arms = {name: DRIVER.stage_rank(record, sim, POOL, KEY_CACHE)
            for name, sim in (("probe", profiles), ("no_product_spectra", {}))}
    assert KEY_CACHE.n_plain == 0, "Local replay exceeds the canonical key budget"
    return r["molecule_id"], arms


def predict(panel, workers):
    src = HERE / f"{panel}_blind_generation.json"
    blind_path, hashes = inputs(panel)
    generation = json.loads(src.read_bytes())
    assert generation["sha256"] == hashes
    c = load_embedded()
    scans = pd.read_parquet(blind_path)
    protonated = scans[scans.adduct.eq(c.HPLUS)]
    queries = {m: list(zip(g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities, strict=True))
               for m,g in protonated.groupby("molecule_id",sort=True)}
    profiles, paths = required_profiles(generation["records"])
    arms = {k: {mid: [] for mid in sorted(scans.molecule_id.unique())} for k in ("probe", "no_product_spectra")}
    tasks = ((r, queries[r["molecule_id"]], {v["smiles"]: profiles[v["smiles"]] for v in r["products"].values()})
             for r in generation["records"])
    with ProcessPoolExecutor(max_workers=workers, initializer=init_ranker) as executor:
        for i, (mid, ranked) in enumerate(executor.map(rank_query, tasks, chunksize=2), 1):
            for name in arms:
                arms[name][mid] = ranked[name]
            if i % 30 == 0:
                print(panel, i, flush=True)
    output = HERE / f"{panel}_probe_ranked_blind.json"
    write(output, dict(generation_sha256=sha(src), canonicalization_fallbacks=0, ranking_workers=workers,
                       profile_batches=paths, complete_profiles=sum(p is not None for p in profiles.values()),
                       attempted_profiles=len(profiles), arms=arms, sources=dict(replay_sha256=sha(Path(__file__)),
                           **{name: sha(HERE / "archived_probe" / name) for name in ("channel.py", "lib.py", "derive.py")})))
    print(panel, output.name, sha(output), flush=True)


def score(panel):
    sys.path.insert(0, str(ROOT / "exp15"))
    from audit_lists import METRIC, scorer

    blind_path, _ = inputs(panel)
    generation_path = HERE / f"{panel}_blind_generation.json"
    generation = json.loads(generation_path.read_bytes())
    path = HERE / f"{panel}_probe_ranked_blind.json"
    frozen = json.loads(path.read_bytes())
    assert sha(generation_path) == frozen["generation_sha256"]
    assert all(sha(HERE / file) == expected for file, expected in frozen["profile_batches"].items())
    labels, native, vt, analog = select_truth(panel, pd.read_parquet(blind_path), generation)
    official = scorer()
    official["canonicalize_smiles_to_ik14"] = cache(official["canonicalize_smiles_to_ik14"])
    composition = official["heavy_atom_composition"] = cache(official["heavy_atom_composition"])
    gold = labels.reset_index()[["molecule_id", "smiles"]]
    census = pd.read_json(HERE / f"{panel}_census.json", typ="series")["rows"]
    by_mid = {row["molecule_id"]: row for row in census}
    all_metrics, cases = {}, {}
    for name, pred in frozen["arms"].items():
        official_input, tail_input, base_input = [], [], []
        scored_rows = []
        for mid in labels.index:
            r = pred[mid]
            mod = [x["smiles"] for x in r]
            truth = labels.at[mid,"truth_metric_key"]
            keys = [canonical(c["smiles"]) if any(t in c["smiles"] for t in ("@", "/", "\\")) else c["mkey"] for c in r]
            raw_rank = rank_or_zero(keys, truth)
            prior = by_mid.get(mid, {})
            entry = dict(molecule_id=mid, name=labels.at[mid, "name"] if raw_rank else None,
                         rank=raw_rank, pool_exact_before_filter=prior.get("gold_generated", False),
                         base_rank=prior.get("base_rank"), vt_rank=prior.get("virtual_rank"))
            if raw_rank:
                entry.update(parent_rank=r[raw_rank-1]["parent_rank"], parent_ev=r[raw_rank-1]["parent_ev"],
                             product_cosine=r[raw_rank-1]["s_sim"])
            official_input.append((mid, ";".join(mod) if mod else "C"))
            if native is not None:
                before = [s.strip() for s in native[mid].split(";") if s.strip()]
                relevant_atoms = {composition(s) for s in [labels.at[mid, "smiles"], *mod]}
                base_keys = [canonical(s) if composition(s) in relevant_atoms else None for s in before]
                # Keep the complete channel order and use at most three absent candidates at the tail.
                seen = set(base_keys)
                tail = []
                for k, s in zip(keys, mod, strict=True):
                    if k not in seen:
                        tail.append(s)
                        seen.add(k)
                    if len(tail) == 3:
                        break
                final = before[:25-len(tail)] + tail
                final_keys = base_keys[:25-len(tail)] + [canonical(s) for s in tail]
                entry.update(base_rank=rank_or_zero(base_keys, truth), tail3_rank=rank_or_zero(final_keys, truth),
                             overlap=len(set(base_keys).intersection(keys)), tail_added=len(tail))
                tail_input.append((mid, ";".join(final)))
                base_input.append((mid, ";".join(before)))
            scored_rows.append(entry)
        official_mrr = lambda rows: official["score"](gold, pd.DataFrame(rows, columns=["molecule_id", "smiles"]), "molecule_id")
        raw_mrr = official_mrr(official_input)
        assert abs(raw_mrr - np.mean([1/r["rank"] if r["rank"] else 0 for r in scored_rows])) < 1e-12
        metrics = dict(n=len(labels), exact_top25=sum(r["rank"] > 0 for r in scored_rows), channel_mrr=raw_mrr)
        if native is not None:
            base_mrr, tail_mrr = official_mrr(base_input), official_mrr(tail_input)
            rescues = [r for r in scored_rows if r["base_rank"] == 0 and r["tail3_rank"] > 0]
            losses = [r for r in scored_rows if r["base_rank"] > 0 and r["tail3_rank"] == 0]
            metrics.update(base_mrr=base_mrr, tail3_mrr=tail_mrr, tail3_mrr_delta=tail_mrr-base_mrr,
                           absent_exact_in_channel_top25=sum(r["base_rank"] == 0 and r["rank"] > 0 for r in scored_rows),
                           tail3_rescues=len(rescues), tail3_losses=len(losses), overlap=sum(r["overlap"] for r in scored_rows),
                           tail3_changed=sum(r["tail_added"] > 0 for r in scored_rows))
        all_metrics[name] = metrics
        cases[name] = scored_rows
    (HERE / f"{panel}_probe_scores.json").write_text(json.dumps(dict(prediction_sha256=sha(path),
         official_metric_sha256=sha(METRIC), metrics=all_metrics, cases=cases), indent=2), encoding="utf-8")
    print(panel, json.dumps(all_metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "predict":
        predict(args.panel, args.workers)
    else:
        score(args.panel)

"""Score complete isobaric windows with fragmentation energy and fragment prevalence."""
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "numba_cache"))
sys.path.insert(0, str(ROOT / "exp19"))
from prepare import PANELS, RUN, blind_queries, digest, load_json, metadata_catalogue, write_json
from score_blind import BLIND, by_identity, canonical, leaders, load_profiles
from run import merge_profiles
from sim_core import PROTON, compare_rows, consensus, prepare_scan

ARMS = ("pooled", "energy", "rare", "energy_rare", "energy_inverted")


def absolute_energy(row):
    orig = str(row.collision_energy_orig).strip().lower()
    unit = str(row.collision_energy_orig_units or "").lower()
    if "%" in orig + unit or "nce" in orig + unit or "normali" in orig + unit:
        return None
    reported = row.collision_energy_ev
    if isinstance(reported, (float, int)) and np.isfinite(reported):
        return abs(float(reported))
    match = re.fullmatch(r"(-?[0-9]+(?:\.[0-9]+)?)\s*(ev(?: \(absolute\))?)?", orig)
    if match and (match[2] or "qtof" in row.instrument_type.lower() or "timstof" in row.instrument_type.lower()):
        return abs(float(match[1]))
    return None


def make_profile_lookup(meta, spectra):
    @lru_cache(maxsize=18000)
    def profile(row, energy):
        triplet = spectra[meta.smiles[row]]
        if energy is not None:
            energy = float(np.clip(energy, 20, 60))
            weights = np.maximum(0, 1 - abs(np.array([20, 40, 60]) - energy) / 20)
            triplet = [(mz, np.asarray(intensity) * w) for (mz, intensity), w in zip(triplet, weights, strict=True) if w]
        return merge_profiles(triplet, float(meta.mass[row]))
    return profile


def peak_weights(profiles, identities, largest):
    by_identity = defaultdict(list)
    for k, (mzs, _) in zip(identities, profiles, strict=True):
        by_identity[k].append(np.rint(mzs * 100).astype(np.int64))
    counts = np.zeros(largest + 4, np.int32)
    for vectors in by_identity.values():
        bins = np.concatenate(vectors)
        nearby = (bins[:, None] + np.arange(-2, 3)).ravel()
        counts[np.unique(nearby[nearby >= 0])] += 1
    normal = 1 + np.log((len(by_identity) + 1) / (counts + 1))
    inverse = normal.copy()
    occupied = np.flatnonzero(counts)
    sorted_bins = occupied[np.argsort(normal[occupied], kind="stable")]
    inverse[sorted_bins] = normal[sorted_bins[::-1]]
    return np.sqrt(normal), np.sqrt(inverse)


def similarities(profiles, identities, query, cutoff, inverted):
    qm, weight = query
    lengths = [len(p[0]) for p in profiles]
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    mz = np.concatenate([p[0] for p in profiles])
    pred = np.concatenate([p[1] for p in profiles])
    rows = np.arange(len(identities), dtype=np.int64)
    native = compare_rows(rows, offsets, mz, pred, qm, weight, cutoff)
    pb = np.rint(mz * 100).astype(np.int64)
    qb = np.rint(qm * 100).astype(np.int64)
    rare, control = peak_weights(profiles, identities, max(pb.max(initial=0), qb.max(initial=0)))
    result = [native]
    for scale in ([rare, control] if inverted else [rare]):
        obs = weight * scale[qb]
        result.append(compare_rows(rows, offsets, mz, pred * scale[pb], qm, obs / np.linalg.norm(obs), cutoff))
    return result


def evaluate_panel(panel, selection, meta, profile):
    source = PANELS[panel] / "blind/casmi_blind_panel.parquet"
    queries, _ = blind_queries(panel)
    views = defaultdict(list)
    table = pd.read_parquet(source)
    for row in table[table.adduct.eq("[M+H]+")].itertuples():
        signal = prepare_scan(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities)
        if len(signal[0]):
            views[row.molecule_id].append((absolute_energy(row), signal))
    records = {arm: [] for arm in ARMS}
    for mid, rows in selection.items():
        if not rows:
            continue
        assert len(views[mid]) == len(queries[mid][1]["pos"])
        smiles = [meta.smiles[r] for r in rows]
        ids = [canonical(s) for s in smiles]
        assert None not in ids
        totals = np.zeros((len(ARMS), len(rows)))
        for energy, signal in views[mid]:
            cutoff = queries[mid][0] + PROTON - 1.5
            native, rare = similarities([profile(r, None) for r in rows], ids, signal, cutoff, False)
            e, er, inv = similarities([profile(r, energy) for r in rows], ids, signal, cutoff, True)
            totals += np.vstack([native, e, rare, er, inv])
        for arm, vals in zip(ARMS, totals / len(views[mid]), strict=True):
            records[arm].extend((mid, sm, "pos", score) for sm, score in zip(smiles, vals, strict=True))
    folder = BLIND / panel
    freeze = load_json(BLIND / "prediction_freeze.json")["panels"][panel]["files"]
    assert all(digest(folder / f) == h for f, h in freeze.items())
    isdb = pd.read_parquet(folder / "isdb_ranked.parquet")
    frozen = pd.read_parquet(folder / "fresh_ranked.parquet").set_index(["molecule_id", "metric_key"]).score.sort_index()
    isdb_first = leaders(isdb)
    output = {mid: {} for mid in queries}
    for arm, values in records.items():
        rows = by_identity(pd.DataFrame(values, columns=["molecule_id", "smiles", "mode", "score"]))
        if arm == "pooled":
            replica = rows.set_index(["molecule_id", "metric_key"]).score.sort_index()
            assert frozen.index.equals(replica.index) and np.allclose(replica, frozen, rtol=0, atol=1e-12)
        heads = {mid: v["metric_key"] for mid, v in leaders(rows).items() if isdb_first.get(mid, {}).get("metric_key") == v["metric_key"]}
        shared = consensus(isdb, rows)
        shared["key"] = shared.smiles.map(canonical)
        tails = {mid: [g.key.tolist() for _, g in part.groupby("rank")] for mid, part in shared.sort_values(["rank", "key"]).groupby("molecule_id")}
        for mid in queries:
            output[mid][arm] = dict(ice=heads.get(mid), tail=tails.get(mid, []))
    path = HERE / f"{panel}_blind.json"
    write_json(path, output)
    print(panel, len(views), sum(v[0] is not None for scans in views.values() for v in scans), flush=True)
    return digest(path)


def main():
    assert rdBase.rdkitVersion == "2026.03.3"
    locked = load_json(RUN / "inference_freeze.json")
    assert digest(RUN / "selection.json") == locked["selection_sha256"]
    selection = load_json(RUN / "selection.json")
    spectra = load_profiles(locked, load_json(RUN / "simulation_receipt.json"))
    meta = metadata_catalogue()
    profile = make_profile_lookup(meta, spectra)
    manifest = {p: evaluate_panel(p, selection[p], meta, profile) for p in PANELS}
    write_json(HERE / "freeze.json", dict(panels=manifest, protocol=digest(HERE / "PROTOCOL.md"), code=digest(Path(__file__))))


if __name__ == "__main__":
    main()

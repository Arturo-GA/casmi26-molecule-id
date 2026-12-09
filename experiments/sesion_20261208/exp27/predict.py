"""Fuse forward and inverse spectral evidence for complete derivative windows."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "exp11"), str(ROOT / "exp03")]
from evaluate_rescues import key
from rank_mist import active_bits, formula

PANELS = ("rypar", "ciead", "myco")
SOURCE = ROOT / "research_wide/parent_probe"
FP = ROOT / "exp11/fingerprints/msg-aug"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def process(panel):
    source = SOURCE / f"{panel}_candidate_scores_blind.parquet"
    data = pd.read_parquet(source)
    generated = SOURCE / f"{panel}_blind_generation.json"
    raw = json.loads(generated.read_bytes())
    assert all(digest(ROOT / file) == h for file, h in raw["sha256"].items())
    assert len(data) == sum(len(r["products"]) for r in raw["records"])
    assert len(data) == len(data.drop_duplicates(["molecule_id", "plain_key"]))
    encoded = FP / f"{panel}.npz"
    assert digest(encoded) == json.loads(encoded.with_suffix(".json").read_bytes())["output_sha256"]
    with np.load(encoded, allow_pickle=False) as z:
        ids = list(z["molecule_id"])
        forms = dict(zip(ids, z["formula"], strict=True))
        probs = {mid: p / np.linalg.norm(p) for mid, p in zip(ids, z["probabilities"], strict=True)}
    mass = pd.read_csv(ROOT / "exp11/results" / f"{panel}_sim_predictions.csv").set_index("molecule_id").median_mass
    pools = {i.decode() for i in np.load(ROOT / "exp01/data/ice/pool_keys.npy", allow_pickle=False)}
    records, diagnostics = [], []
    for mid, g in data[data.score.gt(0) & data.has_triplet].groupby("molecule_id"):
        if mid not in probs:
            continue
        donor = min((i for i in ids if i != mid), key=lambda i: (abs(mass[i] - mass[mid]), i))
        for r in g.itertuples():
            if formula(r.smiles)[0] != forms[mid]:
                continue
            bits = active_bits(r.smiles)
            k = key(r.smiles)
            if k is None or not len(bits):
                continue
            denominator = np.sqrt(len(bits))
            records.append((mid, k, r.score, np.sum(probs[mid][bits]) / denominator,
                            np.sum(probs[donor][bits]) / denominator, k in pools))
    scores = pd.DataFrame(records, columns=["molecule_id", "key", "ice", "real", "donor", "in_pool"])
    scores = scores.groupby(["molecule_id", "key"], as_index=False).max()
    calls = {r["molecule_id"]: {} for r in raw["records"]}
    for inventory in ("complete", "outside_pool"):
        frame = scores if inventory == "complete" else scores[~scores.in_pool]
        for signal in ("real", "donor"):
            ranked = frame.copy()
            ice = ranked.groupby("molecule_id").ice.rank(method="max", ascending=False)
            mist = ranked.groupby("molecule_id")[signal].rank(method="max", ascending=False)
            ranked["joint"] = 1 / (10 + ice) + 1 / (10 + mist)
            ranked["rank"] = ranked.groupby("molecule_id").joint.rank(method="max", ascending=False).astype(int)
            arm = inventory + "_" + signal
            for mid, group in ranked.sort_values(["rank", "key"]).groupby("molecule_id"):
                calls[mid][arm] = group.loc[group["rank"].le(3), "key"].tolist()
            diagnostics.append(ranked[["molecule_id", "key", "rank"]].assign(arm=arm))
    call_path = HERE / f"{panel}_blind.json"
    content = json.dumps(calls, sort_keys=True, separators=(",", ":")).encode()
    if call_path.exists() and call_path.read_bytes() != content:
        raise ValueError("Previously frozen predictions changed")
    call_path.write_bytes(content)
    ranking = HERE / f"{panel}_ranked.parquet"
    pd.concat(diagnostics, ignore_index=True).to_parquet(ranking, index=False)
    return {str(f.relative_to(ROOT)): digest(f) for f in (source, generated, encoded, call_path, ranking)}


if __name__ == "__main__":
    assert rdBase.rdkitVersion == "2026.03.3"
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=PANELS)
    p = parser.parse_args().panel
    hashes = process(p)
    for f in (Path(__file__), HERE / "PROTOCOL.md"):
        hashes[str(f.relative_to(ROOT))] = digest(f)
    (HERE / f"{p}_freeze.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(p, "frozen", flush=True)

"""Score fixed CASMI candidate windows with the public Engine 1 FPNet channel."""

import argparse
import csv
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "fpnet_assets"
CODE = ASSETS / "casmi26-v4b-models" / "code"
CHECKPOINT = ASSETS / "casmi26-fpnet-full1" / "fpnet_full1.pt"
BITS = ASSETS / "casmi26-v2-pool" / "fp_bits.npy"
MAX_QUERY_SPECTRA = 16
FRAGMENT_BUDGET = 600
SPECTRAL_FIELDS = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                   "ms2_normalized_intensities", "collision_energy_ev"]

sys.path.insert(0, str(CODE))
from casmi import chem, fpnet
from casmi.spectra import merge_spectra


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_bank():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = fpnet.FPNet(checkpoint["nbits"], d=checkpoint["d"],
                       layers=checkpoint["layers"], heads=checkpoint.get("heads", 8))
    model.load_state_dict(checkpoint["model"])
    bank = fpnet.ModelBank.__new__(fpnet.ModelBank)
    bank.device = "cpu"
    bank.models = [model.eval()]
    bank.nbits = model.nbits
    bank.dtype = torch.float32
    return bank


def prepare_item(mz, intensity, precursor, adduct, energy, scans, polarity):
    mz, intensity = fpnet.prep_peaks(mz, intensity, precursor)
    known = not np.isnan(energy)
    return dict(mz=mz, it=intensity, prec=precursor, adduct_ix=chem.adduct_index(adduct),
                ce=energy if known else 0.0, ce_known=float(known),
                n_merged=min(scans, 8), mode=float(polarity))


def view_items(rows):
    rows = rows.head(MAX_QUERY_SPECTRA)
    views = [(np.asarray(r.ms2_mzs, dtype=np.float64),
              np.asarray(r.ms2_normalized_intensities, dtype=np.float64), r.precursor_mz,
              r.adduct, np.asarray(r.collision_energy_ev, dtype=np.float64),
              1 if r.ionization_mode == "positive" else -1) for r in rows.itertuples()]
    single = [prepare_item(mz, intensity, precursor, adduct,
                           float(ces.mean()) if ces.size else np.nan, ces.size or 1, polarity)
              for mz, intensity, precursor, adduct, ces, polarity in views]
    merged = []
    for polarity in (1, -1):
        group = [item for item in views if item[-1] == polarity]
        if group:
            mz, intensity = merge_spectra([(item[0], item[1]) for item in group])
            precursor = float(np.median([item[2] for item in group]))
            adducts = [item[3] for item in group]
            adduct = max(set(adducts), key=adducts.count)
            energies = [float(item[4].mean()) for item in group if item[4].size and np.isfinite(item[4].mean())]
            scans = sum(item[4].size or 1 for item in group)
            merged.append(prepare_item(mz, intensity, precursor, adduct,
                                       float(np.mean(energies)) if energies else np.nan, scans, polarity))
    return single, merged


def panel_logits(repo, smoke=False):
    if smoke:
        with (ROOT / "visible_smoke_top25.csv").open(encoding="utf-8", newline="") as handle:
            by_query = {row["query_id"]: row["query_raw_key"] for row in csv.DictReader(handle)}
        scans = pq.read_table(repo / "data/test.parquet", columns=["molecule_id", *SPECTRAL_FIELDS],
                              filters=[("molecule_id", "in", sorted(by_query))]).to_pandas()
        scans["query_raw_key"] = scans["molecule_id"].map(by_query)
    else:
        scans = pq.read_table(repo / "data/train.parquet", columns=["inchikey14", *SPECTRAL_FIELDS],
                              filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
        scans = scans.rename(columns={"inchikey14": "query_raw_key"})
    bank = load_bank()
    output = {}
    for key, group in scans.groupby("query_raw_key", sort=True):
        rows, merged = view_items(group)
        output[key] = (bank.logits(rows).mean(axis=0) + bank.logits(merged).mean(axis=0)) * 0.5
    assert np.isfinite(np.stack(list(output.values()))).all()
    return output


def rank_windows(candidates, logits, top_k):
    bits = np.load(BITS, allow_pickle=False)
    assert bits.ndim == 1 and len(bits) == len(next(iter(logits.values()))) == 10226
    assert np.all(np.diff(bits) > 0) and 0 <= bits[0] < bits[-1] < chem.FP_RAW_BITS

    @lru_cache(maxsize=4096)
    def fingerprint(smiles):
        normalized = chem.standardize_smiles(smiles)
        if normalized is None:
            return None
        return chem.raw_fingerprint(normalized)

    windows = []
    for key, group in candidates.groupby("query_raw_key", sort=True):
        if key not in logits:
            raise ValueError(f"Missing public spectrum for {key}")
        group = group.sort_values("source_smiles", kind="stable").reset_index(drop=True).copy()
        fingerprints = [fingerprint(s) if isinstance(s, str) else None for s in group["source_smiles"]]
        valid = np.array([f is not None for f in fingerprints], dtype=bool)
        scores = np.full(len(group), np.nan, np.float32)
        if valid.any():
            selected = np.stack([f[bits] for f in fingerprints if f is not None]).astype(np.float32)
            scores[valid] = selected @ logits[key]
            np.testing.assert_allclose(scores[valid][0], np.dot(selected[0], logits[key]), rtol=5e-5, atol=1e-3)
        group["fpnet_fz"] = scores
        group = group.sort_values("fpnet_fz", ascending=False, na_position="last", kind="stable")
        group["fpnet_rank"] = pd.array(range(1, len(group) + 1), dtype="Int32")
        group.loc[group.fpnet_fz.isna(), "fpnet_rank"] = pd.NA
        for cutoff in sorted({*top_k, FRAGMENT_BUDGET}):
            group[f"fpnet_top{cutoff}"] = group.fpnet_rank.le(cutoff).fillna(False)
        windows.append(group)
    return pd.concat(windows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--top-k", type=int, nargs="+", default=[25, 60])
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint_hash = sha256(CHECKPOINT)
    if args.logits.exists():
        with np.load(args.logits, allow_pickle=False) as cache:
            assert cache["checkpoint_sha256"].item() == checkpoint_hash
            assert bool(cache["smoke"].item()) == args.smoke
            logits = dict(zip(cache["keys"], cache["logits"], strict=True))
    else:
        logits = panel_logits(args.repo, args.smoke)
        np.savez_compressed(args.logits, keys=np.array(list(logits)), logits=np.stack(list(logits.values())),
                            smoke=args.smoke, checkpoint_sha256=checkpoint_hash)
    print(f"FPNet Full1 {checkpoint_hash}. Logits for {len(logits)} queries.", flush=True)
    if args.candidates is None:
        return
    if args.out is None:
        parser.error("--out is required to score candidate windows")
    if args.candidates.suffix.lower() == ".csv":
        candidates = pd.read_csv(args.candidates)
    else:
        candidates = pd.read_parquet(args.candidates)
    if args.smoke and "source_smiles" not in candidates and "candidate_smiles" in candidates:
        candidates = candidates.rename(columns={"candidate_smiles": "source_smiles"})
    candidates = candidates[["query_raw_key", "source_smiles"]].drop_duplicates()
    ranked = rank_windows(candidates, logits, args.top_k)
    ranked.to_parquet(args.out, index=False)
    metadata = {"arm": "Engine1 FPNet Full1 f.z only", "smoke": args.smoke,
                "scans_per_query_max": MAX_QUERY_SPECTRA, "threads": 2, "precision": "CPU float32",
                "checkpoint_sha256": checkpoint_hash, "fingerprint_bits_sha256": sha256(BITS),
                "input_sha256": sha256(args.candidates), "output_sha256": sha256(args.out),
                "queries": int(ranked.query_raw_key.nunique()), "rows": len(ranked),
                "scored": int(ranked.fpnet_fz.notna().sum()),
                "largest_window": int(ranked.groupby("query_raw_key").size().max()),
                "cutoffs": sorted({*args.top_k, FRAGMENT_BUDGET})}
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()

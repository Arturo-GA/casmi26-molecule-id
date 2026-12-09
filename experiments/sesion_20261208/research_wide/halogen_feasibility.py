"""Measure whether retained MS/MS peaks can support a positive Cl/Br call."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[1]
SPECTRAL_FIELDS = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
ADDUCTS = ("[M+H]+", "[M-H]-")
SHIFTS = {"m1": 1.003355, "m2": 1.9975, "decoy_low": 1.83, "decoy_high": 1.91}
HALOGEN = re.compile(r"Cl|Br")


def truth_from_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse labelled standard {smiles}")
    return any(atom.GetAtomicNum() in (17, 35) for atom in mol.GetAtoms())


def train_sources(path):
    sources = ("enveda-180", "enveda-np-examples")
    chosen = {source: {} for source in sources}
    identities = pq.read_table(
        path, columns=["ingest_lib", "inchikey14", "molecular_formula"],
        filters=[("ingest_lib", "in", sources), ("adduct", "in", ADDUCTS)],
    ).to_pandas().dropna().drop_duplicates(subset=["ingest_lib", "inchikey14"])
    for source, rows in identities.groupby("ingest_lib"):
        rows = [(r.inchikey14, bool(HALOGEN.search(r.molecular_formula))) for r in rows.itertuples()]
        if source == "enveda-180":
            rows.sort(key=lambda row: hashlib.sha256(row[0].encode("ascii")).digest())
            by_truth = {value: [row for row in rows if row[1] == value] for value in (True, False)}
            rows = by_truth[True][:240] + by_truth[False][:720]
        chosen[source] = dict(rows)
    for source, truth in chosen.items():
        records = pq.read_table(
            path, columns=["inchikey14", "ingest_lib", *SPECTRAL_FIELDS],
            filters=[("ingest_lib", "=", source), ("inchikey14", "in", list(truth)),
                     ("adduct", "in", ADDUCTS)],
        ).to_pylist()
        yield source, "inchikey14", records, truth


def external_sources():
    for name, panel in {
        "ciead": ROOT / "exp03/panel/ciead",
        "rypar": ROOT / "exp03/panel",
        "myco": ROOT / "exp07/myco_panel",
    }.items():
        records = pq.read_table(panel / "blind/casmi_blind_panel.parquet").to_pylist()
        labels = json.loads((panel / "labels.json").read_text(encoding="utf-8"))
        truth = {r["molecule_id"]: truth_from_smiles(r["smiles"]) for r in labels}
        yield name, "molecule_id", records, truth


def nearby_peak(mz, intensity, center, tolerance):
    indexes = np.flatnonzero(np.abs(mz - center) <= tolerance)
    if len(indexes) != 1:
        return center, 0.0
    idx = indexes[0]
    return float(mz[idx]), float(intensity[idx])


def summarize_scan(row):
    observed = row["precursor_mz"]
    if row["adduct"] not in ADDUCTS or observed is None or not np.isfinite(observed):
        return None
    mz = np.asarray(row["ms2_mzs"], dtype=float)
    intensity = np.asarray(row["ms2_normalized_intensities"], dtype=float)
    if not mz.size or not np.isfinite(intensity).any() or np.nanmax(intensity) <= 0:
        return None
    intensity /= np.nanmax(intensity)
    parent, base = nearby_peak(mz, intensity, observed, max(0.003, observed * 10e-6))
    if base < 0.30:
        return None
    tolerance = max(0.0025, observed * 4e-6)
    return {key: nearby_peak(mz, intensity, parent + shift, tolerance)[1] / base
            for key, shift in SHIFTS.items()}


def metrics(truth, calls):
    tp = sum(truth[key] for key in calls)
    positive = sum(truth.values())
    return {"calls": len(calls), "tp": tp, "fp": len(calls) - tp,
            "precision": tp / len(calls) if calls else None,
            "sensitivity": tp / positive if positive else None}


def is_flagged(ratios, isotope):
    # Ordinary two-13C combinations scale roughly as M+1 squared over two.
    return ratios[isotope] > max(0.08, ratios["m1"] ** 2 / 2 + 0.06)


def summarize_panel(name, keyfield, records, truth):
    scans = defaultdict(list)
    for row in records:
        ratios = summarize_scan(row)
        if ratios is not None:
            scans[row[keyfield]].append((row["adduct"], ratios))

    def call_set(isotope, repetitions):
        return {key for key, values in scans.items()
                if max(Counter(adduct for adduct, ratios in values if is_flagged(ratios, isotope))
                       .values(), default=0) >= repetitions}

    def observed(key, isotope):
        return any(ratios[isotope] >= 0.01 for _, ratios in scans.get(key, ()))

    def counts(predicate):
        return {str(t).lower(): sum(predicate(k) for k, v in truth.items() if v == t)
                for t in (False, True)}

    return {
        "panel": name, "n_scans": len(records), "n_molecules": len(truth), "n_halogen": sum(truth.values()),
        "n_parent_eligible": len(scans), "n_parent_eligible_scans": sum(map(len, scans.values())),
        "n_parent_eligible_by_truth": counts(lambda key: bool(scans.get(key))),
        "observed_m1_by_truth": counts(lambda key: observed(key, "m1")),
        "observed_m2_by_truth": counts(lambda key: observed(key, "m2")),
        "isotope": {
            iso: {str(min_scans): metrics(truth, call_set(iso, min_scans)) for min_scans in (1, 2)}
            for iso in ("m2", "decoy_low", "decoy_high")
        },
    }


def candidate_census(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["query_id"]].append((int(row["rank"]), bool(HALOGEN.search(row["smiles"]))))
    return {
        "n_lists": len(groups),
        "any_halogen": sum(any(flag for _, flag in values) for values in groups.values()),
        "mixed_halogen_status": sum(0 < sum(flag for _, flag in values) < len(values)
                                    for values in groups.values()),
        "halogen_present_with_nonhalogen_leader": sum(
            not min(values)[1] and any(flag for _, flag in values) for values in groups.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    started = time.monotonic()
    panels = list(external_sources()) + list(train_sources(args.train))
    output = {"panels": [summarize_panel(*item) for item in panels]}
    output["frozen_lists"] = {
        name: candidate_census(ROOT / "baseline" / name) for name in (
            "r78_v589/shortlist_join.csv",
            "historical_r61_outputs/r61_0480_masked_shortlist.csv",
            "historical_r10_outputs/r10_midx0479_shortlist.csv",
        )
    }
    output["elapsed_seconds"] = round(time.monotonic() - started, 2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

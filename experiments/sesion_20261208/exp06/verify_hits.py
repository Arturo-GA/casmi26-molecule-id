"""Audit candidate reference metadata and test normalized whole-spectrum duplication."""

import argparse
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from coverage import PANEL, normalized_adduct

sys.path.insert(0, str(PANEL.parent.parent / "external"))
from check_train_overlap import REPO

PROTON = 1.007276466621
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M-H]-": -PROTON}


def profile(mass, intensity):
    peaks = [(float(m), float(v)) for m, v in zip(mass, intensity, strict=True)
             if isfinite(m) and isfinite(v) and m > 0 and v > 0]
    peaks.sort()
    values = np.asarray(peaks, dtype=np.float64).reshape((-1, 2))
    if len(values):
        values[:, 1] /= np.max(values[:, 1])
    return values


def same_peaks(left, right):
    return (len(left) == len(right) and len(left) > 0 and
            bool(np.all(np.abs(left[:, 0] - right[:, 0]) <= 0.001)) and
            bool(np.all(np.abs(left[:, 1] - right[:, 1]) <= 0.002)))


def parse_peak_string(value):
    if not value:
        return None
    if ";" in value:
        pairs = [list(map(float, pair.split())) for pair in value.split(";") if pair.strip()]
    elif ":" in value:
        pairs = [list(map(float, pair.split(":"))) for pair in value.split()]
    else:
        pairs = json.loads(value)
    return profile(*zip(*pairs, strict=True)) if pairs else None


@lru_cache(maxsize=16)
def official_rows(low, high, adduct):
    path = REPO / "data" / "train.parquet"
    cols = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib"]
    return pq.read_table(path, columns=cols, filters=[("adduct", "=", adduct),
                                                     ("precursor_mz", ">=", low), ("precursor_mz", "<=", high)]).to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    panels = (PANEL, PANEL / "ciead")
    query = {}
    for panel in panels:
        blind = panel / "blind" / "casmi_blind_panel.parquet"
        for scan in pq.read_table(blind).to_pylist():
            query.setdefault(scan["molecule_id"], []).append(scan)
    outputs = []
    processed = set()
    for path in args.inputs:
        for hit in json.loads(path.read_text(encoding="utf-8"))["hits"]:
            adduct = normalized_adduct(hit["adduct"])
            if hit["spectrum_id"] in processed or adduct not in ADDUCT_SHIFT or not hit["compatible_query_adduct_and_ms2"]:
                continue
            processed.add(hit["spectrum_id"])
            precursor = float(hit["precursor"])
            spect = parse_peak_string(hit["peaks"])
            chemical = float(hit["exact_mass"]) + ADDUCT_SHIFT[adduct]
            query_scans = [scan for i in hit["query_ids"] for scan in query[i] if scan["adduct"] == adduct]
            query_masses = [scan["precursor_mz"] for scan in query_scans]
            low, high = min(precursor, chemical, *query_masses) - 0.02, max(precursor, chemical, *query_masses) + 0.02
            native = official_rows(low, high, adduct)
            train_copies, query_copies = [], []
            if spect is not None:
                for scan in native:
                    if same_peaks(spect, profile(scan["ms2_mzs"], scan["ms2_normalized_intensities"])):
                        train_copies.append(scan["ingest_lib"])
                for scan in query_scans:
                    if same_peaks(spect, profile(scan["ms2_mzs"], scan["ms2_normalized_intensities"])):
                        query_copies.append(scan["spectrum_id"])
            outputs.append(dict(query_key=hit["query_key"], query_ids=hit["query_ids"], source_id=hit["spectrum_id"],
                                study=hit["study"], precursor=precursor, expected_precursor=chemical,
                                error_theoretical_ppm=(precursor / chemical - 1) * 1e6,
                                errors_to_query_ppm=[(precursor / target - 1) * 1e6 for target in query_masses],
                                query_duplicates=query_copies, official_rows_tested=len(native),
                                official_duplicates=train_copies, compared_sorted_whole_profile=spect is not None))
    args.output.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Search the published aligned PF1600 MGF and optionally join matching feature areas."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re

from pilot import matched_features, panel_queries, sample_id, summarize


SPECTRA_BYTES = 157844793
QUANT_BYTES = 764575231


def source_genera(metadata):
    recorded = defaultdict(set)
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            normalized = {k.casefold(): v for k, v in row.items() if k}
            sample = sample_id(normalized.get("filename", normalized.get("#sampleid", "")))
            taxon = normalized.get("ncbitaxonomy", "").split("|")[-1].strip()
            name = re.match(r"^([A-Z][a-z-]+)\s+[a-z-]+(?:\s|$)", taxon)
            if sample and name:
                recorded[sample].add(name[1])
    return {sample: next(iter(values)) for sample, values in recorded.items() if len(values) == 1}


def extract_samples(quant, ids, taxonomy):
    extracts = {}
    accepted = set()
    with quant.open(encoding="utf-8-sig", newline="") as stream:
        csv_reader = csv.reader(stream)
        header = next(csv_reader)
        if header[0].casefold().strip() != "row id":
            raise ValueError(f"Unexpected aligned table index column {header[0]!r}")
        header_mapping = {
            i: sample_id(column) for i, column in enumerate(header)
            if "peak area" in column.casefold() and sample_id(column) in taxonomy
        }
        accepted.update(header_mapping.values())
        for line in stream:
            feature = line.split(",", 1)[0].strip('" \r\n')
            if feature not in ids:
                continue
            values = next(csv.reader([line]))
            if len(values) != len(header):
                raise ValueError(f"Unexpected column count for aligned feature {feature}")
            positive = set()
            for col, sample in header_mapping.items():
                value = values[col]
                if value and float(value) > 0:
                    positive.add(sample)
            extracts[feature] = positive
    return extracts, accepted


def run(panels, mgf, quant, metadata, out, allow_partial):
    if not allow_partial and mgf.stat().st_size != SPECTRA_BYTES:
        raise ValueError("The MassIVE MGF does not have the published byte length")
    if quant is not None and quant.stat().st_size != QUANT_BYTES:
        raise ValueError("The MassIVE areas matrix does not have the published byte length")
    totals, index = panel_queries(panels)
    index = {mode: values for mode, values in index.items() if mode == "+"}
    mass_sets = defaultdict(lambda: defaultdict(set))
    hits, counts = defaultdict(dict), Counter()
    with mgf.open("rb") as stream:
        matched_features(stream, "aligned", "+", index, counts, mass_sets, hits)
    features = {row["reference_scan"] for unit in hits.values() for row in unit.values()}
    if not features or quant is None:
        support, allowed = {}, set()
        sample_genus = {}
        scored = {unit: list(rows.values()) for unit, rows in hits.items()}
    else:
        sample_genus = source_genera(metadata)
        support, allowed = extract_samples(quant, features, sample_genus)
        scored = {unit: [dict(row, sample=sample)
                         for row in entries.values() for sample in sorted(support.get(row["reference_scan"], []))]
                  for unit, entries in hits.items()}
    accepted = {gate: mass_sets[gate]["aligned"] for gate in ("mass", "confirmed_mass")}
    report = {"alignment": str(mgf), "alignment_bytes": mgf.stat().st_size,
              "alignment_complete": mgf.stat().st_size == SPECTRA_BYTES,
              "panel_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in panels.items()},
              "extracts_with_genus": len(allowed), "matched_feature_ids": len(features), "counts": counts,
              "area_table_used": bool(allowed), "matched_features_with_extracted_area_rows": len(support),
              "matched_features_with_resolved_extracts": sum(bool(samples) for samples in support.values()),
              "panels": {}}
    summarize(totals, index, scored, {k: v for k, v in sample_genus.items() if k in allowed},
              accepted, report, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    parser.add_argument("--mgf", required=True, type=Path)
    parser.add_argument("--quant", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if bool(args.quant) != bool(args.metadata):
        parser.error("--quant and --metadata are used together")
    panels = {name: Path(path) for name, path in (item.split("=", 1) for item in args.queries)}
    run(panels, args.mgf, args.quant, args.metadata, args.out, args.allow_partial)

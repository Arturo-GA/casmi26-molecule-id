"""Build and query a compact offline index of measured PF1600 spectra."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import tarfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pilot import MASS_PPM, MIN_MATCHED, MIN_SCORE, bounds, match, mgf_spectra, panel_queries
from pilot import parse_taxa, sample_id, signature, summarize


MD5_PF1600 = "bfb51578a6fcebb4771e384b4379e1ab"
SPECTRA = pa.schema([
    ("polarity", pa.string()), ("precursor", pa.float64()), ("extract", pa.int32()),
    ("adduct", pa.string()), ("signature", pa.string()), ("scan", pa.string()),
    ("mz", pa.list_(pa.float64())), ("weight", pa.list_(pa.float64())),
])
MODE = {"pos": "+", "neg": "-"}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def species_name(sample, taxonomy, metadata):
    for text, key in ((taxonomy, "query_otol_species"), (metadata, "organism_species")):
        if text:
            for row in csv.DictReader(StringIO(text.decode("utf-8-sig", errors="replace")), delimiter="\t"):
                if row.get("sample_id") == sample and row.get(key):
                    return row[key]
    return None


def build(archive, lotus, out):
    started = time.perf_counter()
    if digest(archive, "md5") != MD5_PF1600:
        raise ValueError("PF1600 archive must match the frozen public record")
    out.mkdir(exist_ok=False, parents=True)
    spectra_file = out / "pf1600_spectra.parquet"
    extracts = []
    buffer = []
    count = Counter()
    seen = set()
    with pq.ParquetWriter(spectra_file, SPECTRA, compression="zstd", compression_level=5,
                          use_dictionary=["polarity", "extract", "adduct", "scan"]) as output:
        with tarfile.open(archive, "r|gz") as tree:
            current = None
            data = {}

            def flush():
                if current in seen:
                    raise ValueError(f"PF1600 sample is not contiguous: {current}")
                seen.add(current)
                metadata = data.get("metadata", b"")
                taxonomy = data.get("taxonomy", b"")
                materials, genera, families = parse_taxa({current: [taxonomy]}, {current: metadata})
                if current not in materials:
                    return
                metadata_row = dict(extract_id=current, material=materials[current], genus=genera.get(current),
                                    family=families.get(current), species=species_name(current, taxonomy, metadata))
                extract_index = len(extracts)
                extracts.append(metadata_row)
                for mode in MODE:
                    payload = data.get(mode)
                    if payload is None:
                        raise ValueError(f"Missing processed {mode} file for {current}")
                    polarity = MODE[mode]
                    for head, adduct, precursor, _, mz, weight in mgf_spectra(BytesIO(payload), polarity, None, count):
                        buffer.append(dict(polarity=polarity, precursor=precursor, extract=extract_index,
                                           adduct=adduct, signature=signature(polarity, precursor, mz, weight),
                                           scan=head.get("SCANS", head.get("TITLE", "")),
                                           mz=mz.tolist(), weight=weight.tolist()))
                        count["stored_spectra"] += 1
                    if len(buffer) >= 16_384:
                        output.write_table(pa.Table.from_pylist(buffer, schema=SPECTRA))
                        buffer.clear()
                if len(extracts) % 200 == 0:
                    print(f"PF1600 index: {len(extracts)} extracts, {count['stored_spectra']} indexed spectra", flush=True)

            for member in tree:
                if not member.isfile():
                    continue
                sample = sample_id(member.name)
                if not sample:
                    continue
                if sample != current:
                    if current is not None:
                        flush()
                    current, data = sample, {}
                name = Path(member.name).name.lower()
                slot = next((mode for mode in MODE if name.endswith(f"_features_ms2_{mode}.mgf")), None)
                if name.endswith("_taxo_metadata.tsv"):
                    slot = "taxonomy"
                elif name == f"{sample.lower()}_metadata.tsv":
                    slot = "metadata"
                if slot:
                    data[slot] = tree.extractfile(member).read()
            if current is not None:
                flush()
            if buffer:
                output.write_table(pa.Table.from_pylist(buffer, schema=SPECTRA))
    if len(extracts) != 1600 or count["mgf_spectra"] != 1081517:
        raise ValueError("PF1600 index does not reproduce the verified full-extract census")
    (out / "pf1600_extracts.json").write_text(json.dumps(extracts, separators=(",", ":")) + "\n", encoding="utf-8")
    shutil.copyfile(lotus, out / "lotus_structures.parquet")
    files = {}
    for name in ("pf1600_spectra.parquet", "pf1600_extracts.json", "lotus_structures.parquet"):
        path = out / name
        files[name] = dict(bytes=path.stat().st_size, sha256=digest(path))
    summary = {
        "version": 1,
        "pf1600_record": "10.5281/zenodo.10827917",
        "pf1600_archive_md5": MD5_PF1600,
        "lotus_record": "10.5281/zenodo.19360665",
        "extracts": len(extracts),
        "counts": count,
        "files": files,
    }
    (out / "public_index_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Index complete in {time.perf_counter() - started:.1f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def load(dataset):
    manifest = json.loads((dataset / "public_index_manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError("Unexpected PF1600 index version")
    for artifact, spec in manifest["files"].items():
        path = dataset / artifact
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ValueError(f"Invalid PF1600 package artifact {artifact}")
    extracts = json.loads((dataset / "pf1600_extracts.json").read_text(encoding="utf-8"))
    return manifest, extracts, pq.ParquetFile(dataset / "pf1600_spectra.parquet")


def candidate_indices(precursors, polarity, index):
    references = np.asarray(precursors, dtype=np.float64)
    signs = np.asarray(polarity, dtype=str)
    keep = np.zeros(len(references), dtype=bool)
    for mode, (masses, _) in index.items():
        subset = np.flatnonzero(signs == mode)
        start = np.searchsorted(masses, references[subset] / (1 + MASS_PPM), side="left")
        # Including the upper edge preserves the direct parser's inclusive bound.
        end = np.searchsorted(masses, references[subset] / (1 - MASS_PPM), side="right")
        keep[subset] = start < end
    return np.flatnonzero(keep)


def search(dataset, panels, out, protocol_sha256=None):
    manifest, extracts, spectra = load(dataset)
    totals, index = panel_queries(panels)
    material_genera = defaultdict(set)
    for entry in extracts:
        if entry["genus"]:
            material_genera[entry["material"]].add(entry["genus"])
    genera = {material: next(iter(values)) for material, values in material_genera.items() if len(values) == 1}
    mass_sets = defaultdict(set)
    hits = defaultdict(dict)
    considered = 0
    for batch in spectra.iter_batches(batch_size=32_768):
        keep = candidate_indices(batch["precursor"].to_numpy(), batch["polarity"].to_pylist(), index)
        considered += len(keep)
        for row in batch.take(pa.array(keep)).to_pylist():
            sample = extracts[row["extract"]]
            precursor = row["precursor"]
            mz = np.asarray(row["mz"])
            weight = np.asarray(row["weight"])
            for q in bounds(index, precursor, row["polarity"]):
                adduct = row["adduct"]
                if adduct is not None and adduct != q.adduct:
                    continue
                unit = (q.panel, q.mid)
                mass_sets["mass"].add(unit)
                if adduct:
                    mass_sets["confirmed_mass"].add(unit)
                if len(q.mz) < MIN_MATCHED or len(mz) < MIN_MATCHED:
                    continue
                score, n = match(q, mz, weight)
                if n < MIN_MATCHED or score < MIN_SCORE:
                    continue
                evidence = dict(sample=sample["material"], sample_file=sample["extract_id"],
                                query_spectrum=q.spectrum_id, precursor=precursor, adduct=adduct,
                                cosine=round(score, 8), n=n, signature=row["signature"], reference_scan=row["scan"])
                identity = (sample["extract_id"], row["signature"], adduct is not None)
                if identity not in hits[unit] or hits[unit][identity]["cosine"] < score:
                    hits[unit][identity] = evidence
    summary = dict(index_manifest_sha256=digest(dataset / "public_index_manifest.json"),
                   panel_sha256={name: digest(path) for name, path in panels.items()},
                   extract_count=len(extracts), extracts_with_genus=len(genera),
                   library_statistics=manifest["counts"], scored_reference_windows=considered, panels={})
    results = {unit: list(items.values()) for unit, items in hits.items()}
    summarize(totals, index, results, genera, mass_sets, summary, out, protocol_sha256)
    return summary


if __name__ == "__main__":
    main = argparse.ArgumentParser(description=__doc__)
    sub = main.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--archive", required=True, type=Path)
    b.add_argument("--lotus", required=True, type=Path)
    b.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True, type=Path)
    s.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    s.add_argument("--out", required=True, type=Path)
    args = main.parse_args()
    if args.command == "build":
        build(args.archive, args.lotus, args.out)
    else:
        panels = {name: Path(path) for name, path in (value.split("=", 1) for value in args.queries)}
        search(args.index, panels, args.out)

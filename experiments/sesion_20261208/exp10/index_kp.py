"""Extract and index exclusively the experimental KP337 spectra and sample taxa."""

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


EXP05 = Path(__file__).resolve().parents[1] / "exp05"
sys.path[:0] = [str(EXP05 / "competition_candidate"), str(EXP05)]
from pf_index import SPECTRA
from pilot import peaks, signature


URI = "https://enpkg.commons-lab.org/kg/"
SUBJECT = re.compile(rf"<{re.escape(URI)}lcms_feature_(mzspec:[^>]+)>\s+a\s+enpkg:LCMSFeature\s*;")
# These are feature-level measured values, not annotation-level predicates.
PARENT = re.compile(r'enpkg:has_parent_mass\s+"([^"]+)"')
RAW = re.compile(r'enpkg:has_raw_spectrum\s+"([^"]+)"')
POLARITY = re.compile(r'enpkg:has_ionization\s+"([^"]+)"')
USI = re.compile(r'enpkg:has_usi\s+"([^"]+)"')
SAMPLE_TAXON = re.compile(r'enpkg:submitted_taxon\s+"([^"]+)"')
TAXON_ID = re.compile(r"enpkg:has_wd_id(?:_[a-z0-9]+)?\s+wd:(Q\d+)")
GENUS = re.compile(r"^([A-Z][a-z-]+)\s+[a-z][a-z-]+\b")


def parse_taxon(data):
    accepted = set()
    for block in data.split("\n\n"):
        label = SAMPLE_TAXON.search(block)
        wikidata = TAXON_ID.search(block)
        if label and wikidata:
            species = label[1].strip()
            genus = GENUS.match(species)
            if genus:
                accepted.add((genus[1], species, wikidata[1]))
    if len(accepted) == 1:
        return next(iter(accepted))
    return (None, None, None)


def parse_features(data, sample, internal_index, counter):
    for block in data.split("\n\n"):
        subject = SUBJECT.search(block)
        if not subject:
            continue
        counter["feature_statements"] += 1
        parent = PARENT.search(block)
        raw = RAW.search(block)
        polarity = POLARITY.search(block)
        usi = USI.search(block)
        if not all((parent, raw, polarity, usi)):
            counter["missing_experimental_fields"] += 1
            continue
        public_id = usi[1]
        if (public_id != subject[1] or polarity[1] != "pos"
                or not re.fullmatch(rf"mzspec:MSV000093464:{sample}_Positive_features_ms2_pos\.mgf:scan:\d+",
                                    public_id)):
            raise ValueError(f"Unexpected experimental feature identity: {public_id}")
        precursor = float(parent[1])
        if not np.isfinite(precursor) or precursor <= 0:
            counter["invalid_precursor"] += 1
            continue
        pairs = ast.literal_eval(raw[1])
        if not pairs:
            counter["empty_spectra"] += 1
            continue
        mz, intensities = zip(*pairs)
        mz, weight = peaks(mz, intensities, precursor)
        counter["accepted_spectra"] += 1
        yield dict(polarity="+", precursor=precursor, extract=internal_index,
                   adduct=None, signature=signature("+", precursor, mz, weight),
                   scan=public_id, mz=mz.tolist(), weight=weight.tolist())


def build(graphs, plan, out):
    sources = json.loads(plan.read_text(encoding="utf-8"))
    counts = Counter()
    metadata = []
    buffer = []
    out.mkdir(exist_ok=True, parents=True)
    with pq.ParquetWriter(out / "spectra.parquet", SPECTRA, compression="zstd", compression_level=5) as stream:
        for entry in sources:
            path = graphs / entry["name"]
            if not path.is_file():
                counts["unavailable_graphs"] += 1
                continue
            payload = path.read_bytes()
            checksum = hashlib.md5(payload, usedforsecurity=False).hexdigest()
            if checksum != entry["md5"] or len(payload) != entry["size"]:
                raise ValueError(f"Downloaded graph differs from Zenodo: {path.name}")
            text = gzip.decompress(payload).decode("utf-8")
            sample = entry["name"].split("_")[1]
            taxon, species, qid = parse_taxon(text)
            accepted_index = len(metadata)
            extracted = list(parse_features(text, sample, accepted_index, counts))
            if not extracted:
                counts["graphs_without_experimental_spectra"] += 1
                continue
            if taxon:
                counts["extracts_with_resolved_genus"] += 1
            metadata.append(dict(extract_id=sample, material=sample, genus=taxon,
                                 species=species, taxon_wikidata=qid, zenodo_record=entry["record"]))
            buffer.extend(extracted)
            if len(buffer) >= 8192:
                stream.write_table(pa.Table.from_pylist(buffer, schema=SPECTRA))
                buffer.clear()
        if buffer:
            stream.write_table(pa.Table.from_pylist(buffer, schema=SPECTRA))
    (out / "extracts.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {"planned_extracts": len(sources), "indexed_extracts": len(metadata),
               "genera": len({row["genus"] for row in metadata if row["genus"]}),
               "counts": counts, "positive_only": True,
               "data_sha256": hashlib.sha256((out / "spectra.parquet").read_bytes()).hexdigest()}
    (out / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graphs", "plan", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    build(args.graphs, args.plan, args.out)

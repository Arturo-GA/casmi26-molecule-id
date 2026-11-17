"""Curator-only MassBank census; no predictions or model/library ingestion."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import re
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/g0_novelty_20261116"))
from inventory_sources import windows_cpu_affinity, peak_working_set_bytes

import pyarrow as pa
import pyarrow.parquet as pq

ARCHIVE = ROOT / "data/external/massbank202611_census/MassBank-data-2026.11.zip"
TABLE = ARCHIVE.parent / "curator_metadata.parquet"
INDEX = ROOT / "experiments/g0_closure_20261116/data/identities.sqlite"
OUT = HERE / "census_summary.json"
KEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
SCHEMA = pa.schema([(name, pa.string()) for name in (
    "record_path", "accession", "source", "raw_inchikey", "raw_key14", "smiles",
    "license", "ms_type", "ion_mode", "instrument_type", "adduct", "precursor_mz",
)] + [("nist_mentioned", pa.bool_()), ("deprecated", pa.bool_()), ("preliminary_metadata_usable", pa.bool_()),
      ("local_source_mask", pa.int32())])


def header_fields(text: str) -> dict:
    fields = {}
    for line in text.splitlines():
        if line.startswith("PK$PEAK:"):
            break
        for prefix, field in (
            ("ACCESSION: ", "accession"), ("LICENSE: ", "license"),
            ("CH$SMILES: ", "smiles"), ("CH$LINK: INCHIKEY ", "raw_inchikey"),
            ("AC$MASS_SPECTROMETRY: MS_TYPE ", "ms_type"),
            ("AC$MASS_SPECTROMETRY: ION_MODE ", "ion_mode"),
            ("AC$INSTRUMENT_TYPE: ", "instrument_type"),
            ("MS$FOCUSED_ION: PRECURSOR_TYPE ", "adduct"),
            ("MS$FOCUSED_ION: PRECURSOR_M/Z ", "precursor_mz"),
        ):
            if line.startswith(prefix):
                fields[field] = line[len(prefix):].strip()
        if "NIST" in line.upper():
            fields["nist_mentioned"] = True
        if line.startswith("DEPRECATED:"):
            fields["deprecated"] = True
    return fields


def main():
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    if OUT.exists() or TABLE.exists():
        raise FileExistsError("Preserve previous census; use a distinct protocol/run for revisions")
    if not INDEX.exists():
        raise FileNotFoundError("Wait for the local identity census to finish before membership joins")
    receipt = json.loads((HERE / "source_metadata.json").read_text(encoding="utf-8"))
    assert ARCHIVE.stat().st_size == receipt["bytes"] == 249795019
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    conn = sqlite3.connect(INDEX.resolve().as_uri() + "?mode=ro", uri=True)
    source_map = [dict(zip(("source_index", "id", "relative_path", "key_column", "key_semantics"), r))
                  for r in conn.execute("SELECT source_index,id,relative_path,key_column,key_semantics FROM sources")]
    membership = {}
    counters = Counter()
    ms_types, licenses, institutions, candidate_institutions = (Counter() for _ in range(4))
    all_keys, usable_keys, absent_keys = (set() for _ in range(3))
    overlap = Counter()
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive, pq.ParquetWriter(TABLE, SCHEMA, compression="zstd") as writer:
        for info in archive.infolist():
            if not info.filename.endswith(".txt") or info.is_dir():
                continue
            if time.monotonic() - start > 600 or peak_working_set_bytes() > 2 * 1024**3:
                raise RuntimeError("Census CPU or memory cap exceeded")
            if info.file_size > 2 * 1024**2:
                counters["oversize_text_skipped"] += 1
                continue
            content = archive.read(info).decode("utf-8", errors="replace")
            if not content.startswith("ACCESSION:"):
                continue
            row = header_fields(content)
            row["record_path"] = info.filename
            parts = info.filename.split("/")
            row["source"] = parts[1] if len(parts) > 2 else "unknown"
            raw = row.get("raw_inchikey", "").removeprefix("InChIKey=")
            key = raw[:14] if KEY.fullmatch(raw) else None
            row["raw_key14"] = key
            row["nist_mentioned"] = row.get("nist_mentioned", False)
            row["deprecated"] = row.get("deprecated", False)
            license_name = row.get("license", "")
            license_upper = license_name.upper()
            license_ok = (license_upper.startswith("CC BY") or license_upper.startswith("CC0")) and not any(
                x in license_upper for x in ("-NC", "-ND", " NONCOMMERCIAL", " NO DERIVATIVES"))
            usable = bool(key and row.get("ms_type") == "MS2" and row.get("smiles") not in (None, "", "N/A")
                          and license_ok and not row["nist_mentioned"] and not row["deprecated"])
            row["preliminary_metadata_usable"] = usable
            if key not in membership and key is not None:
                hit = conn.execute("SELECT source_mask FROM tokens WHERE key_token=?", (key,)).fetchone()
                membership[key] = hit[0] if hit else 0
            mask = membership.get(key, 0)
            row["local_source_mask"] = mask if key else None
            counters["records"] += 1
            counters["missing_or_malformed_key"] += key is None
            counters["nist_mentioned"] += row["nist_mentioned"]
            counters["deprecated"] += row["deprecated"]
            counters["preliminary_usable_records"] += usable
            ms_types[row.get("ms_type", "missing")] += 1
            licenses[license_name or "missing"] += 1
            institutions[row["source"]] += 1
            if key:
                all_keys.add(key)
            if usable:
                usable_keys.add(key)
                if not mask:
                    absent_keys.add(key)
                    candidate_institutions[row["source"]] += 1
            rows.append({field.name: row.get(field.name) for field in SCHEMA})
            if len(rows) >= 2048:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                rows.clear()
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    for key in usable_keys:
        for source in source_map:
            if membership[key] & (1 << source["source_index"]):
                overlap[source["id"]] += 1
    conn.close()
    summary = {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_receipt": "source_metadata.json", "source_index": str(INDEX.relative_to(ROOT)),
        "metadata_table": str(TABLE.relative_to(ROOT)), "metadata_table_bytes": TABLE.stat().st_size,
        "counts": dict(counters), "ms_types": dict(ms_types), "licenses": dict(licenses),
        "institutions_record_counts": dict(institutions),
        "all_raw_keys": len(all_keys), "preliminary_usable_raw_keys": len(usable_keys),
        "usable_raw_keys_absent_from_partial_local_union": len(absent_keys),
        "usable_raw_keys_overlap_by_source": dict(overlap),
        "absent_candidate_records_by_institution": dict(candidate_institutions),
        "source_index_map": source_map,
        "interpretation": {
            "G0_passed": False, "official_identity_normalization_done": False,
            "complete_Bstar_closure": False, "historical_reserve_exclusions_applied": False,
            "natural_C_T_L_eligible_count": None, "evaluation_panel_created": False,
            "new_source_ingested_into_training_or_retrieval": False,
            "license_screen_is_preliminary": True,
            "nist_policy": "Conservatively exclude every header mentioning NIST; cross-references alone do not establish NIST training provenance",
            "absence_meaning": "Published raw first InChIKey block absent in a partial local token union; neither official metric identity absence nor PubChem absence established",
        },
        "resources": {"elapsed_seconds": time.monotonic() - start, "peak_memory_bytes": peak_working_set_bytes(),
                      "affinity": affinity, "gpu_hours": 0, "rental_usd": 0},
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"records": counters["records"], "usable_raw_keys": len(usable_keys),
                      "raw_absent_candidates": len(absent_keys), "G0_passed": False,
                      "seconds": round(summary["resources"]["elapsed_seconds"], 2)}))


if __name__ == "__main__":
    main()

"""Bounded public-key census. No query panel, SMILES, spectra, models or network."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import collections
import hashlib
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "experiments/g0_novelty_20261116"
sys.path.insert(0, str(PREVIOUS))
from inventory_sources import SOURCES, checked_path, peak_working_set_bytes, windows_cpu_affinity

DATA = HERE / "data"
INDEX = DATA / "identities.sqlite"
SUMMARY = HERE / "sources_summary.json"
RESULTS = HERE / "RESULTS.txt"
MAX_SECONDS = 600
MAX_MEMORY = 2 * 1024**3
MAX_NEW_BYTES = 1024**3
KEY_COLUMN = {
    "official_train": "inchikey14", "visible_test": None,
    "coconut_2026_09": "inchikey", "r35_public_catalogue": "key",
    "v589_pool_cache": "key", "massbank_harmonized": "inchikey",
    "extlib_spectra_metadata": "inchikey14", "extlib_mass_catalogue": "inchikey14",
}
KEY_SEMANTICS = {
    "official_train": "published_raw_inchikey14",
    "visible_test": "no_chemical_identity_column_read",
    "coconut_2026_09": "first_block_of_published_inchikey",
    "r35_public_catalogue": "historical_metric_key_claim_not_revalidated",
    "v589_pool_cache": "historical_pool_key_contract_not_revalidated",
    "massbank_harmonized": "first_block_of_published_inchikey",
    "extlib_spectra_metadata": "published_raw_inchikey14",
    "extlib_mass_catalogue": "published_raw_inchikey14",
}
KEY14 = re.compile(r"[A-Z]{14}\Z")
KEY27 = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]\Z")
REVIEWED_CODE = (
    "experiments/r32_representation_foundation/census.py",
    "experiments/r32_representation_foundation/prepare.py",
    "experiments/r70_parent_feasibility_census/upload/component_mask.py",
    "tools/metric_key.py",
)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    started = utc()
    start = time.perf_counter()
    cpu_start = time.process_time()
    if INDEX.exists() or SUMMARY.exists() or RESULTS.exists():
        raise FileExistsError("Preserve earlier runs; outputs are never overwritten")
    assert (HERE / "PROTOCOL.txt").is_file(), "Protocol must predate the census"
    affinity = windows_cpu_affinity()
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    previous_path = PREVIOUS / "sources_manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    assert [(x["id"], x["relative_path"]) for x in previous["parquet_sources"]] == [
        (entry[0], entry[1]) for entry in SOURCES
    ]
    DATA.mkdir(exist_ok=True)
    bound_failure = []

    def guard() -> None:
        elapsed = time.perf_counter() - start
        peak = peak_working_set_bytes()
        written = sum(p.stat().st_size for p in DATA.iterdir() if p.is_file())
        if elapsed > MAX_SECONDS or peak > MAX_MEMORY or written > MAX_NEW_BYTES:
            bound_failure.append({"seconds": elapsed, "peak_bytes": peak, "new_data_bytes": written})
            raise RuntimeError("Census resource cap exceeded")

    def sql_progress() -> int:
        try:
            if time.perf_counter() - start > MAX_SECONDS:
                bound_failure.append({"reason": "SQLite deadline"})
                return 1
            return 0
        except Exception:
            return 1

    connection = sqlite3.connect(INDEX)
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.set_progress_handler(sql_progress, 100000)
    connection.execute("CREATE TABLE tokens(key_token TEXT PRIMARY KEY, source_mask INTEGER NOT NULL) WITHOUT ROWID")
    connection.execute("CREATE TABLE sources(source_index INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, relative_path TEXT NOT NULL, key_column TEXT, key_semantics TEXT NOT NULL)")
    connection.execute("CREATE TABLE metadata(name TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
    connection.execute("INSERT INTO metadata VALUES('identity_contract', 'Observed source key tokens; not official-normalized identity closure')")
    connection.execute("INSERT INTO metadata VALUES('status', 'building')")
    connection.commit()
    records = []
    try:
        for source_index, (source_id, relative, role, origin) in enumerate(SOURCES):
            guard()
            path = checked_path(relative)
            before = path.stat()
            snapshot = previous["parquet_sources"][source_index]
            assert (before.st_size, before.st_mtime_ns) == (snapshot["bytes"], snapshot["mtime_ns"]), source_id
            key_column = KEY_COLUMN[source_id]
            bit = 1 << source_index
            connection.execute("INSERT INTO sources VALUES(?,?,?,?,?)",
                               (source_index, source_id, relative, key_column, KEY_SEMANTICS[source_id]))
            connection.commit()
            counts = collections.Counter()
            source_start = time.perf_counter()
            with pq.ParquetFile(path) as parquet:
                assert parquet.metadata.num_rows == snapshot["rows"]
                if key_column is not None:
                    for batch in parquet.iter_batches(batch_size=32768, columns=[key_column], use_threads=False):
                        guard()
                        distinct = set()
                        for value in batch.column(0).to_pylist():
                            counts["rows_read"] += 1
                            if value is None or value == "":
                                counts["null_or_empty"] += 1
                                continue
                            if not isinstance(value, str):
                                counts["invalid_nonstring"] += 1
                                continue
                            token = value.strip()
                            if token != value:
                                counts["whitespace_trimmed"] += 1
                            if KEY14.fullmatch(token):
                                counts["valid_14_rows"] += 1
                            elif KEY27.fullmatch(token):
                                counts["valid_27_rows"] += 1
                                token = token[:14]
                            else:
                                counts["invalid_format"] += 1
                                continue
                            counts["valid_rows"] += 1
                            distinct.add(token)
                        connection.executemany(
                            "INSERT INTO tokens VALUES(?,?) ON CONFLICT(key_token) DO UPDATE SET source_mask=tokens.source_mask|excluded.source_mask WHERE (tokens.source_mask&excluded.source_mask)=0",
                            ((token, bit) for token in distinct),
                        )
                        connection.commit()
                after = path.stat()
                assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), source_id
            unique = connection.execute("SELECT count(*) FROM tokens WHERE (source_mask & ?) != 0", (bit,)).fetchone()[0]
            if key_column is not None:
                assert counts["rows_read"] == snapshot["rows"]
                assert counts["rows_read"] == counts["valid_rows"] + counts["null_or_empty"] + counts["invalid_nonstring"] + counts["invalid_format"]
                assert 0 <= unique <= counts["valid_rows"]
            record = {
                "source_index": source_index, "source_bit": bit, "id": source_id,
                "relative_path": relative, "bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns, "footer_rows": snapshot["rows"],
                "key_column_read": key_column, "key_semantics": KEY_SEMANTICS[source_id],
                "counts": dict(counts), "unique_observed_key_tokens": unique,
                "duplicate_valid_rows": counts["valid_rows"] - unique,
                "elapsed_seconds": time.perf_counter() - source_start,
                "official_normalization_verified": False,
                "model_training_exposure": "unknown",
                "equivalence_to_current_Bstar_mount": "unknown",
            }
            records.append(record)
            print(json.dumps({"source": source_id, "rows_read": counts["rows_read"],
                              "distinct_tokens": unique, "seconds": round(record["elapsed_seconds"], 3)}), flush=True)

        guard()
        union_count = connection.execute("SELECT count(*) FROM tokens").fetchone()[0]
        mask_distribution = {str(mask): count for mask, count in connection.execute(
            "SELECT source_mask, count(*) FROM tokens GROUP BY source_mask ORDER BY source_mask"
        )}
        assert sum(mask_distribution.values()) == union_count
        matrix = []
        for left in records:
            row = []
            for right in records:
                count = sum(n for mask, n in mask_distribution.items()
                            if int(mask) & left["source_bit"] and int(mask) & right["source_bit"])
                row.append(count)
            assert row[left["source_index"]] == left["unique_observed_key_tokens"]
            matrix.append(row)
            left["tokens_exclusive_to_this_allowlisted_source"] = mask_distribution.get(str(left["source_bit"]), 0)
        assert all(matrix[i][j] == matrix[j][i] for i in range(8) for j in range(8))
        quick_check = connection.execute("PRAGMA quick_check").fetchall()
        assert quick_check == [("ok",)], quick_check
        connection.execute("UPDATE metadata SET value='complete' WHERE name='status'")
        connection.execute("INSERT INTO metadata VALUES('eligible_C_T_L_assessed','false')")
        connection.commit()
    finally:
        connection.close()

    guard()
    index_hash = digest(INDEX)
    guard()
    metadata_path = ROOT / "submissions/public_best_20261116/ready/kernel-metadata.json"
    attachments = json.loads(metadata_path.read_text(encoding="utf-8"))
    exact_local_relations = {
        "samartalwar/casmi-2026-spectral-library-massbankharmonized": ["massbank_harmonized"],
        "takumuhata/casmi26-extlib": ["extlib_spectra_metadata", "extlib_mass_catalogue"],
    }
    dependency_map = [{
        "dataset": name, "directly_named_sources_in_this_index": exact_local_relations.get(name, []),
        "current_mounted_version_equivalence": "unknown",
        "identity_catalogue_or_model_exposure_closed": False,
        "note": "Runtime-only attachment; no chemical identity index needed" if name.startswith("metric/")
                else "Identity/exposure closure not established by this partial index",
    } for name in attachments.get("dataset_sources", [])]
    elapsed = time.perf_counter() - start
    result = {
        "status": "partial_public_token_closure_complete_G0_not_passed",
        "started_utc": started, "finished_utc": utc(), "G0_passed": False,
        "sources_count": 8, "sources_with_identity_columns": 7,
        "public_rows_read": sum(r["counts"].get("rows_read", 0) for r in records),
        "observed_key_token_union": union_count,
        "identity_contract": "First InChIKey block extracted syntactically from source fields; derived historical keys preserved. Not an official-normalized identity union.",
        "scope": {"gpu": False, "network": False, "model_weights_read": False,
                  "SMILES_columns_read": False, "spectra_read": False,
                  "protected_panel_files_opened": False, "query_panel_selected": False,
                  "structure_normalization_run": False},
        "opaque_reserve_exclusion": {
            "certified_global_guard_found": False, "query_selection_enabled": False,
            "finding": "Reviewed R32 code consumes identity/scaffold tables and writes sealed confirmation; R70 mask covers a particular40-query/24-withdrawal retrieval fixture, not a demonstrated global protected-panel guard.",
            "reviewed_code_sha256": {p: digest(ROOT / p) for p in REVIEWED_CODE},
            "reserve_data_files_read": [],
            "next_step": "A custodian must supply opaque identity/alias/spectral exclusion membership with documented coverage before any new train-derived query panel is selected.",
        },
        "sources": records, "source_mask_distribution": mask_distribution,
        "intersection_matrix_order": [r["id"] for r in records],
        "intersection_matrix": matrix,
        "intersection_caveat": "Equal observed tokens only; tautomer/alias differences and malformed source keys prevent certification of absence under the official metric.",
        "index": {"relative_path": str(INDEX.relative_to(ROOT)), "bytes": INDEX.stat().st_size,
                  "sha256": index_hash, "sqlite_quick_check": "ok",
                  "lookup": "SELECT source_mask FROM tokens WHERE key_token = ?",
                  "read_only_connection": "sqlite3.connect('file:.../identities.sqlite?mode=ro', uri=True)",
                  "version_equivalence_to_Bstar": "unknown", "git_ignored": True},
        "Bstar_partial_map": dependency_map,
        "Bstar_kernel_sources": attachments.get("kernel_sources", []),
        "Bstar_catalogue_closure_complete": False,
        "Bstar_spectral_reference_closure_complete": False,
        "Bstar_training_exposure_closure_complete": False,
        "natural_C_T_L_eligible_count": None,
        "new_external_source_assessed": False,
        "pins": {"protocol_sha256": digest(HERE / "PROTOCOL.txt"),
                 "script_sha256": digest(Path(__file__)),
                 "previous_manifest_sha256": digest(previous_path),
                 "CPU_helper_sha256": digest(PREVIOUS / "inventory_sources.py"),
                 "Bstar_attachment_metadata_sha256": digest(metadata_path)},
        "resources": {"cpu_affinity": affinity, "elapsed_seconds": elapsed,
                      "process_cpu_seconds": time.process_time() - cpu_start,
                      "peak_working_set_bytes": peak_working_set_bytes(),
                      "new_data_bytes": sum(p.stat().st_size for p in DATA.iterdir() if p.is_file()),
                      "max_seconds": MAX_SECONDS, "max_memory_bytes": MAX_MEMORY,
                      "max_new_data_bytes": MAX_NEW_BYTES, "rental_cost_usd": 0, "GPU_hours_new": 0},
    }
    guard()
    with SUMMARY.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    lines = [
        "G0 — CENSO PRACTICO DE EXPOSICION PUBLICA, CIERRE PARCIAL",
        f"Inicio UTC:{started}; fin UTC:{result['finished_utc']}.",
        "Estado: censo técnico completado. G0 científico NO SUPERADO.",
        "", "RESULTADO REAL", 
        f"Ocho fuentes reconciliadas; siete columnas de claves leídas; {result['public_rows_read']:,} filas públicas de claves.",
        f"Unión de tokens observados:{union_count:,}. NO es una unión de identidades oficiales normalizadas.",
        f"Índice SQLite:{INDEX.stat().st_size:,}bytes; quick_check=ok; SHA256:{index_hash}.",
        "No se leyeron columnas SMILES, espectros, pesos ni archivos de paneles protegidos.",
        "", "FUENTES (tokens distintos; claves inválidas/vacías)",
    ]
    for r in records:
        c = r["counts"]
        invalid = sum(c.get(k, 0) for k in ("null_or_empty", "invalid_nonstring", "invalid_format"))
        lines.append(f"{r['id']}: {r['unique_observed_key_tokens']:,}; {invalid:,}. Campo:{r['key_column_read']}.")
    lines += [
        "", "RESERVAS Y NOVEDAD",
        "El código revisado no aporta un guard global opaco certificado para R21/R22/R27fold0/R32.",
        "La máscara R70 es de un fixture específico; R32 depende de tablas de identidad/scaffold.",
        "No se abrieron esas tablas o reservas. No se eligió ningún nuevo panel.",
        "La unión incluye train como universo público de exposición, no como consultas.",
        "La ausencia en este índice sólo nomina candidatos a revisar; no prueba C natural, T o L.",
        "Los tokens históricos pueden usar normalización distinta del InChIKey publicado.",
        "Faltan cierre completo de B*, contrato oficial, exclusiones opacas y fuente externa nueva.",
        "", "RECURSOS",
        f"Tiempo:{elapsed:.3f}s; CPUproceso:{result['resources']['process_cpu_seconds']:.3f}s; pico:{result['resources']['peak_working_set_bytes']/1024**2:.2f}MiB.",
        "Un CPU lógico por afinidad; PyArrow CPU/IO1/1. Límites:600s,2GiBRAM,1GiBnuevosdatos.",
        "Sin red/GPU/entrenamiento/normalización molecular; alquilerUS$0.",
        "", "USO SIGUIENTE",
        "Cruzar una fuente externa separada mediante SELECT source_mask FROM tokens WHERE key_token=? en modo read-only.",
        "Los raw-ausentes requieren después verificar equivalencia oficial y el universo de referencias completo.",
        "El índice permanece en data/ ignorado por Git; fuentes_summary conserva sólo agregados.",
    ]
    with RESULTS.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    print(json.dumps({"status": result["status"], "union_tokens": union_count,
                      "index_bytes": INDEX.stat().st_size, "seconds": elapsed,
                      "G0_passed": False}), flush=True)


if __name__ == "__main__":
    main()

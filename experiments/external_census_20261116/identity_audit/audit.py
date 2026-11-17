"""Bounded CPU identity audit of only the externally censused raw absences."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/g0_novelty_20261116"))
sys.path.insert(0, str(ROOT / "tools"))
from inventory_sources import windows_cpu_affinity, peak_working_set_bytes
import metric_key as local_metric
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

INPUT = ROOT / "data/external/massbank202611_census/curator_metadata.parquet"
INDEX = ROOT / "experiments/g0_closure_20261116/data/identities.sqlite"
SUMMARY = HERE / "summary.json"
OUTPUT = HERE / "data/identity_records.parquet"
MAX_SECONDS = 120
MAX_MEMORY = 2 * 1024**3


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def instrument_family(value):
    value = (value or "").upper()
    for family in ("DESI", "ESI", "APCI", "APPI", "MALDI", "EI", "CI"):
        if re.search(r"(?<![A-Z])" + family + r"(?![A-Z])", value):
            return family
    return "unknown_or_other"


def precursor_value(value):
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed > 0 else None
    except (TypeError, ValueError):
        return None


def main():
    start, cpu_start = time.monotonic(), time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    if SUMMARY.exists() or OUTPUT.exists() or (HERE / "RESULTS.txt").exists():
        raise FileExistsError("Preserve prior results; no output is overwritten")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("This protocol requires RDKit 2026.03.3")
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    def guard():
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError("120-second analysis cap reached")
        if peak_working_set_bytes() > MAX_MEMORY:
            raise MemoryError("2-GiB memory cap reached")

    class BudgetCallback(rdMolStandardize.TautomerEnumeratorCallback):
        def __call__(self, mol, result):
            return time.monotonic() - start < MAX_SECONDS

    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetCallback(BudgetCallback())
    local_metric._canon().SetCallback(BudgetCallback())
    source_summary = json.loads((HERE.parent / "census_summary.json").read_text(encoding="utf-8"))
    closure = json.loads((ROOT / "experiments/g0_closure_20261116/sources_summary.json").read_text(encoding="utf-8"))
    index_hash = sha256(INDEX)
    assert index_hash == closure["index"]["sha256"]
    conn = sqlite3.connect(INDEX.resolve().as_uri() + "?mode=ro", uri=True)
    assert conn.execute("SELECT value FROM metadata WHERE name='status'").fetchone()[0] == "complete"
    source_map = [{"source_index": r[0], "id": r[1]} for r in conn.execute("SELECT source_index,id FROM sources")]
    before = (INPUT.stat().st_size, INPUT.stat().st_mtime_ns)
    table = pq.read_table(INPUT, filters=[("preliminary_metadata_usable", "=", True),
                                         ("ms_type", "=", "MS2"),
                                         ("local_source_mask", "=", 0)], use_threads=False)
    rows = table.to_pylist()
    del table
    raw_keys = {r["raw_key14"] for r in rows}
    assert len(raw_keys) == source_summary["usable_raw_keys_absent_from_partial_local_union"] == 112
    assert len(rows) == sum(source_summary["absent_candidate_records_by_institution"].values())
    assert all(not r["nist_mentioned"] and not r["deprecated"] for r in rows)
    cache, masks = {}, {}

    def membership(key):
        if not key:
            return None
        if key not in masks:
            result = conn.execute("SELECT source_mask FROM tokens WHERE key_token=?", (key,)).fetchone()
            masks[key] = result[0] if result else 0
        return masks[key]

    for row in rows:
        guard()
        smiles = row["smiles"]  # Exact published text: no strip, serialization or reparsing intermediary.
        text_hash = hashlib.sha256(smiles.encode("utf-8")).hexdigest()
        if text_hash not in cache:
            result = {"exact_smiles_sha256": text_hash, "smiles_parse_ok": False,
                      "derived_raw_inchikey": None, "derived_raw_key14": None,
                      "local_metric_key14": None, "enumeration_status": None,
                      "enumerated_tautomers": None, "error_code": None}
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    result["error_code"] = "smiles_parse_failed"
                else:
                    result["smiles_parse_ok"] = True
                    full = Chem.MolToInchiKey(mol) or None
                    result["derived_raw_inchikey"] = full
                    result["derived_raw_key14"] = full[:14] if full else None
                    direct = Chem.Mol(mol)
                    Chem.RemoveStereochemistry(direct)
                    enum_result = enumerator.Enumerate(direct)
                    result["enumeration_status"] = str(enum_result.status)
                    result["enumerated_tautomers"] = len(enum_result)
                    guard()
                    result["local_metric_key14"] = local_metric.metric_key(smiles)
                    if not result["local_metric_key14"]:
                        result["error_code"] = "local_metric_key_failed"
                    elif enum_result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
                        result["error_code"] = "enumeration_not_completed"
            except (TimeoutError, MemoryError):
                raise
            except Exception as exc:
                result["error_code"] = "rdkit_" + type(exc).__name__
            cache[text_hash] = result
        row.update(cache[text_hash])
        raw = row["derived_raw_key14"]
        metric = row["local_metric_key14"]
        row["producer_vs_smiles_raw14_mismatch"] = raw != row["raw_key14"] if raw else None
        row["producer_vs_smiles_fullkey_mismatch"] = row["derived_raw_inchikey"] != row["raw_inchikey"].removeprefix("InChIKey=") if raw else None
        row["producer_vs_metric14_mismatch"] = metric != row["raw_key14"] if metric else None
        row["derived_raw_vs_metric14_mismatch"] = raw != metric if raw and metric else None
        row["derived_raw_local_source_mask"] = membership(raw)
        row["metric_local_source_mask"] = membership(metric)
        row["any_derived_token_positive_match"] = bool(row["derived_raw_local_source_mask"] or row["metric_local_source_mask"])
        row["instrument_family"] = instrument_family(row.get("instrument_type"))
        row["precursor_mz_numeric"] = precursor_value(row.get("precursor_mz"))
        row["precursor_valid_positive"] = row["precursor_mz_numeric"] is not None
        row["ion_mode_recognized"] = (row.get("ion_mode") or "").upper() in {"POSITIVE", "NEGATIVE"}
        row["adduct_present"] = bool(row.get("adduct") and row["adduct"] != "N/A")
    guard()
    assert before == (INPUT.stat().st_size, INPUT.stat().st_mtime_ns)
    conn.close()

    def grouped(column):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row.get(column) or "missing")].append(row)
        return {key: {"records": len(items), "producer_raw_keys": len({r["raw_key14"] for r in items})}
                for key, items in sorted(groups.items())}

    def counted(predicate):
        matching = [row for row in rows if predicate(row)]
        return {"records": len(matching), "producer_raw_keys": len({r["raw_key14"] for r in matching}),
                "exact_smiles": len({r["exact_smiles_sha256"] for r in matching})}

    metrics = {name: counted(lambda row, name=name: row.get(name) is True) for name in (
        "smiles_parse_ok", "producer_vs_smiles_raw14_mismatch", "producer_vs_smiles_fullkey_mismatch",
        "producer_vs_metric14_mismatch", "derived_raw_vs_metric14_mismatch",
        "any_derived_token_positive_match", "precursor_valid_positive", "ion_mode_recognized", "adduct_present")}
    metrics["metric_positive_token_match"] = counted(lambda r: bool(r["metric_local_source_mask"]))
    metrics["derived_raw_positive_token_match"] = counted(lambda r: bool(r["derived_raw_local_source_mask"]))
    metrics["no_derived_token_match_unresolved"] = counted(lambda r: not r["any_derived_token_positive_match"])
    metrics["enumeration_completed"] = counted(lambda r: r["enumeration_status"] == "Completed")
    metrics["error_or_incomplete"] = counted(lambda r: r["error_code"] is not None)
    metrics["esi_and_basic_metadata_present"] = counted(lambda r: r["instrument_family"] == "ESI" and r["precursor_valid_positive"] and r["ion_mode_recognized"] and r["adduct_present"])
    license_by_source = {source: dict(Counter(row["license"] for row in rows if row["source"] == source))
                         for source in sorted({r["source"] for r in rows})}
    metric_hits_by_source = {}
    for source in source_map:
        bit = 1 << source["source_index"]
        metric_hits_by_source[source["id"]] = counted(lambda r, bit=bit: bool((r["metric_local_source_mask"] or 0) & bit))
    precursors = [r["precursor_mz_numeric"] for r in rows if r["precursor_valid_positive"]]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), OUTPUT, compression="zstd")
    pins = {str(path.relative_to(ROOT)): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in (
        INPUT, INDEX, Path(__file__), HERE / "PROTOCOL.txt", ROOT / "tools/metric_key.py",
        ROOT / "research/nist_update/COMPETITION.md", HERE.parent / "census_summary.json")}
    summary = {
        "status": "completed_partial_identity_audit_G0_not_passed", "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "input_selection": "preliminary_metadata_usable=True AND ms_type=MS2 AND local_source_mask=0",
        "counts": {"selected_records": len(rows), "producer_raw_keys": len(raw_keys), "exact_smiles": len(cache),
                   "derived_raw_keys": len({r["derived_raw_key14"] for r in rows if r["derived_raw_key14"]}),
                   "local_metric_keys": len({r["local_metric_key14"] for r in rows if r["local_metric_key14"]})},
        "identity_findings": metrics,
        "groups": {column: grouped(column) for column in ("source", "license", "adduct", "ion_mode", "instrument_type", "instrument_family", "enumeration_status", "error_code")},
        "license_record_counts_by_source": license_by_source,
        "precursor_mz_summary": {"valid_records": len(precursors), "min": min(precursors) if precursors else None,
                                 "max": max(precursors) if precursors else None},
        "metric_positive_token_matches_by_source": metric_hits_by_source,
        "identity_contract": {"rdkit": rdBase.rdkitVersion, "python": sys.version.split()[0],
                              "implementation": "tools/metric_key.py local implementation of published contract",
                              "order": "exact SMILES -> parse -> remove stereochemistry -> canonical tautomer -> InChIKey14",
                              "official_package_byte_parity_certified": False,
                              "enumerator_max_tautomers": enumerator.GetMaxTautomers(),
                              "enumerator_max_transforms": enumerator.GetMaxTransforms(),
                              "roundtrip_before_identity": False},
        "interpretation": {"G0_passed": False, "natural_C_T_L_eligible_count": None,
                           "complete_Bstar_closure": False, "historical_reserve_exclusions_applied": False,
                           "evaluation_panel_created": False, "training_or_retrieval_ingestion": False,
                           "positive_match_use": "Conservative exclusion by derived token equality only; source keys may be historical/unrevalidated",
                           "absence_meaning": "Unresolved against a partial mixed-contract token index, never certified canonical absence",
                           "instrument_metadata": "ESI/basic fields do not establish CASMI suitability or spectral quality",
                           "licenses": "Literal source licenses; CC BY-SA obligations require separate handling"},
        "output": {"path": str(OUTPUT.relative_to(ROOT)), "bytes": OUTPUT.stat().st_size, "sha256": sha256(OUTPUT)},
        "pins": pins,
        "resources": {"elapsed_seconds": time.monotonic() - start, "process_cpu_seconds": time.process_time() - cpu_start,
                      "peak_working_set_bytes": peak_working_set_bytes(), "cpu_affinity": affinity,
                      "max_seconds": MAX_SECONDS, "max_memory_bytes": MAX_MEMORY, "GPU_hours": 0, "rental_usd": 0},
    }
    guard()
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["G0-B1 — Resultado de auditoría local de identidad; G0 NO SUPERADO", "",
             f"Registros seleccionados: {len(rows)}; claves RAW publicadas: {len(raw_keys)}; SMILES exactos únicos: {len(cache)}.",
             f"Claves derivadas sin tautomerizar: {summary['counts']['derived_raw_keys']}; claves de métrica local: {summary['counts']['local_metric_keys']}.",
             f"Publicado vs SMILES exacto, bloque14 discrepante: {metrics['producer_vs_smiles_raw14_mismatch']}.",
             f"Publicado vs métrica local discrepante: {metrics['producer_vs_metric14_mismatch']}.",
             f"Coincidencia positiva derivada de cualquier ruta: {metrics['any_derived_token_positive_match']}.",
             f"Sin coincidencia derivada, todavía sin certificar: {metrics['no_derived_token_match_unresolved']}.",
             f"Errores/enum incompleta: {metrics['error_or_incomplete']}.",
             f"ESI y campos básicos presentes: {metrics['esi_and_basic_metadata_present']}.", "",
             "Licencias, fuentes, aductos, instrumentos, modos y precursor: desglose literal en summary.json.",
             "Normalización: implementación local del contrato publicado, RDKit 2026.03.3, texto exacto.",
             "No se ha certificado equivalencia byte a byte con un paquete oficial. No se serializa/relee antes de identidad.",
             "Cruce de tokens contra unión parcial: sólo descarta coincidencias; las ausencias no certifican C, T ni L.",
             "No se seleccionó panel, no se abrieron reservas, no se usaron modelos/scores ni se ingirieron bibliotecas.",
             "Siguiente paso: cruzar RAW publicados/derivados con los metadatos completos de B* y revisar discordancias;",
             "cerrar las equivalencias canónicas/exposición/exclusiones antes de elegir cualquier panel.", "",
             f"Recursos: {summary['resources']['elapsed_seconds']:.3f} s wall, {summary['resources']['process_cpu_seconds']:.3f} s CPU, "
             f"pico {summary['resources']['peak_working_set_bytes'] / 1024**2:.2f} MiB, CPU1, 0 GPU, 0 USD.",
             f"Parquet por registro: {OUTPUT.stat().st_size} bytes, data/ ignorado; no se publican SMILES/claves en el agregado."]
    (HERE / "RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "counts": summary["counts"], "identity_findings": metrics,
                      "resources": summary["resources"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

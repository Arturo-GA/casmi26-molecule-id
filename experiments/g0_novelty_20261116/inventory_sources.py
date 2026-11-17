"""G0: inventory eight allowlisted public Parquet files without reading rows.

Run with the existing CPU environment and bytecode disabled:
  .venv/Scripts/python.exe -B experiments/g0_novelty_20261116/inventory_sources.py

Only footers/stat and four small B* metadata JSON files are read. Existing
outputs are never overwritten. No network, model loading, normalization,
reserved panel access, data hashing, GPU or training is performed.
"""
from __future__ import annotations

import os

for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import ctypes
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "sources_manifest.json"
RESULTS = HERE / "RESULTS.txt"
BASE = "submissions/public_best_20261116"
MAX_SECONDS = 30 * 60
MAX_MEMORY = 2 * 1024**3
MAX_OUTPUT_BYTES = 10 * 1024**2
MAX_METADATA_BYTES = 2 * 1024**2

SOURCES = (
    ("official_train", "data/train.parquet", "training_and_reference",
     "competition:enveda-CASMI26-molecule-id-mass-spectra"),
    ("visible_test", "data/test.parquet", "format_and_execution_only",
     "competition:enveda-CASMI26-molecule-id-mass-spectra"),
    ("coconut_2026_09", "data/external/coconut/coconut_structures.parquet",
     "structure_catalogue", "COCONUT:2026-09-local-derived"),
    ("r35_public_catalogue", "experiments/r35_open_retrieval/catalogue/representations.parquet",
     "historical_public_catalogue_cache", "local:train-plus-COCONUT"),
    ("v589_pool_cache", ".cache/r79_v589_core_v1/pool_meta.parquet",
     "historical_candidate_pool", "local:V589-pool-current-Bstar-equivalence-unknown"),
    ("massbank_harmonized", ".cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet",
     "accessible_spectral_reference", "samartalwar/casmi-2026-spectral-library-massbankharmonized"),
    ("extlib_spectra_metadata", ".cache/r80_polarity/recovery_v1/mounts/casmi26-extlib/ext_meta.parquet",
     "accessible_spectral_reference_metadata", "takumuhata/casmi26-extlib"),
    ("extlib_mass_catalogue", ".cache/r80_polarity/recovery_v1/mounts/casmi26-extlib/ext_mass.parquet",
     "accessible_structure_catalogue", "takumuhata/casmi26-extlib"),
)
METADATA = {
    "attachments": f"{BASE}/ready/kernel-metadata.json",
    "dependency_versions": f"{BASE}/selected_source/dependency_versions.json",
    "code_parity": f"{BASE}/ready/code_parity_manifest.json",
    "build_audit": f"{BASE}/BUILD_AUDIT.json",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def windows_cpu_affinity() -> dict:
    """Limit this short-lived process, without changing other applications."""
    if os.name != "nt":
        if hasattr(os, "sched_getaffinity"):
            available = os.sched_getaffinity(0)
            selected = min(available)
            os.sched_setaffinity(0, {selected})
            return {"enforced": True, "logical_cpu": selected}
        raise RuntimeError("A one-CPU affinity API is required for this inventory")
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
    )
    kernel.GetProcessAffinityMask.restype = wintypes.BOOL
    kernel.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    kernel.SetProcessAffinityMask.restype = wintypes.BOOL
    handle = kernel.GetCurrentProcess()
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    selected = process_mask.value & -process_mask.value
    if not selected or not kernel.SetProcessAffinityMask(handle, selected):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"enforced": True, "logical_cpu": selected.bit_length() - 1,
            "original_mask": process_mask.value, "selected_mask": selected}


def peak_working_set_bytes() -> int:
    if os.name != "nt":
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
    )
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def checked_path(relative: str) -> Path:
    path = ROOT / relative
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
        raise ValueError(f"Allowlisted source outside workspace or not a file: {relative}")
    return path


def main() -> None:
    start = time.perf_counter()
    cpu_start = time.process_time()
    started = utc_now()
    if OUTPUT.exists() or RESULTS.exists():
        raise FileExistsError("Preserve existing G0 receipts; this script never overwrites outputs")
    affinity = windows_cpu_affinity()
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    metadata = {}
    metadata_receipts = []
    for label, relative in METADATA.items():
        path = checked_path(relative)
        if path.stat().st_size > MAX_METADATA_BYTES:
            raise ValueError(f"Metadata exceeds the small-file cap: {relative}")
        raw = path.read_bytes()
        metadata[label] = json.loads(raw)
        metadata_receipts.append({"label": label, "relative_path": relative,
                                  "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})

    version_snapshot = metadata["dependency_versions"]
    versions = {item["ref"]: item for item in version_snapshot.get("sources", [])}
    items = []
    for label, relative, role, origin in SOURCES:
        if time.perf_counter() - start > MAX_SECONDS:
            raise TimeoutError("Inventory exceeded its 30-minute cap")
        path = checked_path(relative)
        before = path.stat()
        with pq.ParquetFile(path) as parquet:
            footer = parquet.metadata
            schema = parquet.schema_arrow
            record = {
                "id": label, "relative_path": relative, "absolute_path": str(path),
                "bytes": before.st_size, "mtime_ns": before.st_mtime_ns,
                "rows": footer.num_rows, "row_groups": footer.num_row_groups,
                "footer_serialized_bytes": footer.serialized_size,
                "schema": [{"name": field.name, "type": str(field.type), "nullable": field.nullable}
                           for field in schema],
                "role": role, "declared_origin": origin,
                "rows_read": 0, "data_sha256": None,
                "data_sha256_note": "Not computed: footer/stat-only operation",
                "identity_normalization_verified": False,
                "novelty_C_T_L_assessed": False,
                "model_training_exposure": "unknown",
                "equivalence_to_current_Bstar_mount": "unknown",
            }
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source changed during footer inventory: {relative}")
        if origin in versions:
            entry = versions[origin]
            record["remote_version_metadata_only"] = {
                "ref": origin, "current_version_reported": entry.get("current_version"),
                "available_at_snapshot": entry.get("available"),
                "snapshot_checked_utc": version_snapshot.get("checked_utc"),
                "local_bytes_match_reported_version": "unknown",
                "live_network_verification_performed": False,
            }
        items.append(record)

    assert len(items) == 8 and len({item["relative_path"] for item in items}) == 8
    assert all(item["rows"] > 0 and item["row_groups"] > 0 and item["schema"] for item in items)
    attachments = metadata["attachments"]
    elapsed = time.perf_counter() - start
    peak = peak_working_set_bytes()
    if elapsed > MAX_SECONDS or peak > MAX_MEMORY:
        raise RuntimeError("Inventory resource cap exceeded")
    result = {
        "status": "inventory_complete_G0_not_passed", "started_utc": started,
        "finished_utc": utc_now(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": {"network_used": False, "gpu_used": False, "training_performed": False,
                  "model_weights_read": False, "protected_panels_opened": False,
                  "rows_read": 0, "large_data_hashed": False, "structure_normalization_run": False,
                  "protected_panels_excluded_from_allowlist": ["R21", "R22", "R27 fold0", "R32"]},
        "resources": {"cpu_affinity": affinity, "pyarrow_cpu_threads": pa.cpu_count(),
                      "pyarrow_io_threads": pa.io_thread_count(), "elapsed_seconds": elapsed,
                      "process_cpu_seconds": time.process_time() - cpu_start,
                      "peak_working_set_bytes": peak, "rental_cost_usd": 0,
                      "gpu_hours_new": 0, "python": platform.python_version(),
                      "pyarrow": pa.__version__, "executable": sys.executable,
                      "limits": {"seconds": MAX_SECONDS, "memory_bytes": MAX_MEMORY,
                                 "output_bytes": MAX_OUTPUT_BYTES}},
        "parquet_file_count": len(items),
        "parquet_bytes_declared": sum(item["bytes"] for item in items),
        "parquet_rows_declared": sum(item["rows"] for item in items),
        "row_count_note": "Sum across heterogeneous overlapping files, not unique identities or eligible examples",
        "parquet_sources": items, "small_metadata_inputs": metadata_receipts,
        "Bstar": {
            "kernel": attachments.get("id"),
            "upstream": metadata["code_parity"].get("upstream_ref"),
            "upstream_sha256_declared": metadata["code_parity"].get("upstream_sha256"),
            "payload_sha256_declared": metadata["code_parity"].get("output_sha256"),
            "dataset_sources_declared": attachments.get("dataset_sources", []),
            "kernel_sources_declared": attachments.get("kernel_sources", []),
            "catalogue_closure_complete": False, "spectral_reference_closure_complete": False,
            "training_exposure_closure_complete": False,
            "scored_historical_version_equivalence": "unknown",
            "metadata_availability_is_not_version_equivalence": True,
        },
        "G0": {
            "passed": False, "natural_C_T_L_eligible_count": None, "diverse_families_count": None,
            "new_evaluation_panel_created": False,
            "training_identity_exclusion_does_not_prove_natural_C": True,
            "pending": [
                "Close the exact Bstar catalogue and spectral-reference universe with source/version provenance",
                "Validate official identity normalization before membership joins",
                "Obtain opaque exclusions without opening historical reserved labels",
                "Select an external evaluation source not already incorporated into the system",
                "Measure aggregate natural C/T/L membership and diversity before training",
            ],
        },
    }
    payload = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if len(payload) > MAX_OUTPUT_BYTES:
        raise ValueError("Manifest exceeds output cap")
    json.loads(payload)
    report = f"""G0 — INVENTARIO REPRODUCIBLE DE FUENTES PUBLICAS
Estado: inventario CPU completado; G0 NO SUPERADO.
Inicio UTC: {started}
Fin UTC: {result['finished_utc']}

Se inspeccionaron ocho Parquet mediante stat/footers/esquemas y cuatro JSON
pequeños de metadatos B*. No se leyeron filas, pesos ni etiquetas reservadas.
No se abrió R21/R22/R27 fold0/R32. No hubo red, GPU, entrenamiento,
normalización de estructuras ni hash de datos grandes. Los hashes registrados
corresponden únicamente al script y a los cuatro JSON pequeños.

Parquet: {len(items)} archivos, {result['parquet_bytes_declared']:,} bytes declarados,
{result['parquet_rows_declared']:,} filas declaradas en sus footers. Esta suma
mezcla archivos solapados de funciones distintas: no son identidades únicas,
ejemplos independientes ni casos elegibles C∩T∩L.

Tiempo transcurrido de importación/lectura/preparación: {elapsed:.6f} segundos.
CPU del proceso: {result['resources']['process_cpu_seconds']:.6f} segundos.
Un CPU lógico por afinidad; PyArrow CPU/IO=1/1.
Pico de memoria del proceso: {peak:,} bytes ({peak / 1024**2:.2f} MiB).
Coste nuevo de alquiler: US$0. GPU-h nuevas:0.
Manifiesto: sources_manifest.json ({len(payload):,} bytes).
Los tiempos se toman antes de las escrituras pequeñas finales.

El cierre de catálogos, bibliotecas y exposición de entrenamiento de B* sigue
incompleto. La coincidencia entre montajes locales y versiones remotas actuales
se registra DESCONOCIDA. Los metadatos de disponibilidad no demuestran que
sean los bytes que obtuvieron el score histórico. No se creó un panel nuevo ni
se contó su elegibilidad: esos campos son null, no cero casos demostrados.

Siguiente operación: completar un manifiesto de cierre de estructuras/referencias
accesibles y exclusiones opacas; validar identidad oficial; después censar una
fuente externa aún no incorporada. Excluir identidades del entrenamiento nuevo
puede demostrar T cuando esté auditado, pero no garantiza C natural. No iniciar
una campaña grande ni convertir una exclusión artificial en novedad natural.

Ejecución: .venv/Scripts/python.exe -B experiments/g0_novelty_20261116/inventory_sources.py
El script preserva recibos existentes y rechaza sobrescribirlos.
"""
    with OUTPUT.open("xb") as stream:
        stream.write(payload)
    with RESULTS.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
    print(json.dumps({"status": result["status"], "parquet_files": len(items),
                      "metadata_files": len(metadata_receipts), "manifest_bytes": len(payload),
                      "elapsed_seconds": elapsed, "peak_memory_bytes": peak,
                      "G0_passed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

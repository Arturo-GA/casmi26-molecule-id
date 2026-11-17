"""Download one versioned key array and measure exact raw-key membership.

No model execution; per-key results remain exclusively under ignored data/.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[_name] = "1"

import ctypes
from ctypes import wintypes
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/external/pubchem_membership_20261116"
CURATOR = ROOT / "data/external/massbank202611_census/curator_metadata.parquet"
DATASET = "dmitriigluzdov/casmi26-pubchem-popularity-prior"
VERSION = 13
FILE = "pc_ik14.npy"
EXPECTED_BYTES = 1482256974
STORAGE_LIMIT = 4 * 1024**3
MEMORY_LIMIT = 2 * 1024**3
SCAN_LIMIT = 600
BLOCK_ROWS = 1000000
SUMMARY: dict = {}
JOB_HANDLE = None


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def resource_limits() -> dict:
    """Enforce one available CPU and a 2GiB process-commit ceiling on Windows."""
    global JOB_HANDLE
    assert os.name == "nt", "This audited launcher requires Windows resource controls"
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    proc = k.GetCurrentProcess()
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    assert k.GetProcessAffinityMask(proc, ctypes.byref(process_mask), ctypes.byref(system_mask))
    selected = process_mask.value & -process_mask.value
    assert k.SetProcessAffinityMask(proc, selected), ctypes.get_last_error()

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(x, ctypes.c_ulonglong) for x in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    JOB_HANDLE = k.CreateJobObjectW(None, None)
    assert JOB_HANDLE, ctypes.get_last_error()
    lim = Extended(); lim.BasicLimitInformation.LimitFlags = 0x100; lim.ProcessMemoryLimit = MEMORY_LIMIT
    assert k.SetInformationJobObject(JOB_HANDLE, 9, ctypes.byref(lim), ctypes.sizeof(lim)), ctypes.get_last_error()
    assert k.AssignProcessToJobObject(JOB_HANDLE, proc), ctypes.get_last_error()
    return dict(cpu_affinity_enforced=True, logical_cpu=selected.bit_length()-1, original_mask=process_mask.value,
                process_memory_limit_bytes=MEMORY_LIMIT, process_memory_limit_enforced=True)


def memory() -> dict:
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True); k.GetCurrentProcess.restype = wintypes.HANDLE
    p = ctypes.WinDLL("psapi", use_last_error=True)
    p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters(); c.cb = ctypes.sizeof(c)
    assert p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), ctypes.sizeof(c))
    assert c.WorkingSetSize <= MEMORY_LIMIT, "Working set exceeds 2GiB"
    return dict(working_set_bytes=c.WorkingSetSize, peak_working_set_bytes=c.PeakWorkingSetSize,
                private_commit_bytes=c.PagefileUsage, peak_private_commit_bytes=c.PeakPagefileUsage)


def storage() -> int:
    value = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert value <= STORAGE_LIMIT, "4GiB data-storage ceiling exceeded"
    SUMMARY["peak_data_storage_bytes"] = max(value, SUMMARY.get("peak_data_storage_bytes", 0))
    return value


def save_summary() -> None:
    (HERE / "summary.json").write_text(json.dumps(SUMMARY, indent=2) + "\n", encoding="utf-8")


def specific_download(client, owner: str, slug: str, name: str, max_bytes: int) -> dict:
    """Use only Kaggle's single-file request; refuse oversized or multi-file archives."""
    import requests
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    q = ApiDownloadDatasetRequest(); q.owner_slug=owner; q.dataset_slug=slug
    q.dataset_version_number=VERSION; q.file_name=name
    response = client.datasets.dataset_api_client.download_dataset(q)
    target = DATA / name
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = DATA / (name.replace("/", "_") + ".download.json")
    if target.is_file() and receipt_path.is_file():
        rec = json.loads(receipt_path.read_text())
        assert rec["dataset"] == DATASET and rec["version"] == VERSION and rec["file_name"] == name
        assert target.stat().st_size == rec["file_bytes"]
        # Avoid another request body/download on a rerun; scan relies on recorded download hash.
        return dict(rec, reused_existing_verified_download=True)
    partial = DATA / (name.replace("/", "_") + ".download.part")
    assert not partial.exists(), "A partial download exists; inspect it before retrying"
    h = hashlib.sha256(); n=0; started=time.monotonic(); next_progress=128 << 20
    with requests.get(response.request.url, stream=True, timeout=(15, 45)) as r:
        r.raise_for_status()
        length = int(r.headers.get("Content-Length", "0") or 0)
        assert not length or length <= max_bytes, "Single-file response exceeds its size ceiling; whole-dataset download refused"
        assert not length or storage()+length <= STORAGE_LIMIT
        with partial.open("wb") as out:
            for chunk in r.iter_content(4 << 20):
                if not chunk: continue
                n+=len(chunk)
                assert n <= max_bytes, "Response exceeds single-file ceiling"
                out.write(chunk); h.update(chunk)
                storage(); memory()
                if name == FILE and n >= next_progress:
                    print(json.dumps(dict(stage="download",bytes_received=n,elapsed_s=round(time.monotonic()-started,1))),flush=True)
                    next_progress+=128 << 20
    archived = zipfile.is_zipfile(partial)
    if archived:
        with zipfile.ZipFile(partial) as z:
            members=[x for x in z.infolist() if not x.is_dir()]
            assert len(members)==1 and members[0].filename.replace("\\", "/").split("/")[-1]==Path(name).name, "Archive is not the requested single file; refusing extraction"
            item=members[0]
            assert item.file_size<=max_bytes and storage()+item.file_size<=STORAGE_LIMIT
            if name == FILE: assert item.file_size==EXPECTED_BYTES, "Unexpected key-array size in ZIP"
            hh=hashlib.sha256(); written=0
            with z.open(item) as source,target.open("wb") as out:
                while True:
                    chunk=source.read(8 << 20)
                    if not chunk:break
                    written+=len(chunk);assert written<=max_bytes
                    out.write(chunk);hh.update(chunk);storage();memory()
            file_hash=hh.hexdigest()
    else:
        partial.replace(target);file_hash=h.hexdigest()
    if name == FILE: assert target.stat().st_size==EXPECTED_BYTES, "Unexpected key-array byte count"
    rec=dict(dataset=DATASET,version=VERSION,file_name=name,file_bytes=target.stat().st_size,file_sha256=file_hash,
             download_bytes=n,download_sha256=h.hexdigest(),zip=archived,elapsed_seconds=round(time.monotonic()-started,3),completed_utc=utc())
    receipt_path.write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
    if partial.exists():
        assert partial.resolve().is_relative_to(DATA.resolve())
        partial.unlink()
    storage()
    return rec


def expected_hashes(value) -> set[str]:
    found=set()
    if isinstance(value, dict):
        for key,item in value.items():
            if str(key).endswith(FILE):
                if isinstance(item,str) and re.fullmatch(r"[a-fA-F0-9]{64}",item):found.add(item.lower())
                if isinstance(item,dict):
                    for label,v in item.items():
                        if "sha256" in label.lower() and isinstance(v,str) and re.fullmatch(r"[a-fA-F0-9]{64}",v):found.add(v.lower())
            if key in ("name","path","file","file_name") and isinstance(item,str) and item.endswith(FILE):
                for label,v in value.items():
                    if "sha256" in label.lower() and isinstance(v,str) and re.fullmatch(r"[a-fA-F0-9]{64}",v):found.add(v.lower())
            found.update(expected_hashes(item))
    elif isinstance(value,list):
        for item in value:found.update(expected_hashes(item))
    return found


def main() -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    start=time.monotonic();cpu_start=time.process_time()
    DATA.mkdir(parents=True,exist_ok=True)
    SUMMARY.update(status="started",started_utc=utc(),dataset=DATASET,dataset_version=VERSION,file_name=FILE,
                   script_sha256=digest(Path(__file__)),protocol_sha256=digest(HERE/"PROTOCOL.txt"),
                   source_path=str(CURATOR.relative_to(ROOT)),source_sha256=digest(CURATOR),
                   gpu_hours_new=0,training_performed=False,new_notebook_launched=False,
                   storage_limit_bytes=STORAGE_LIMIT,scan_limit_seconds=SCAN_LIMIT)
    SUMMARY["resources"]=resource_limits();pa.set_cpu_count(1);pa.set_io_thread_count(1)
    table=pq.read_table(CURATOR,columns=["raw_key14","preliminary_metadata_usable","local_source_mask"])
    raw=table.to_pydict()
    targets=sorted({k for k,u,m in zip(raw["raw_key14"],raw["preliminary_metadata_usable"],raw["local_source_mask"]) if u and m==0})
    assert len(targets)==112 and all(isinstance(k,str) and re.fullmatch("[A-Z]{14}",k) for k in targets), "Target contract changed; no target keys printed"
    SUMMARY["target_unique_keys"]=len(targets);SUMMARY["target_keyset_sha256"]=hashlib.sha256("\n".join(targets).encode()).hexdigest()
    del table,raw
    storage();save_summary()
    api=KaggleApi();api.authenticate();owner,slug=DATASET.split("/")
    with api.build_kaggle_client() as client:
        q=ApiGetDatasetRequest();q.owner_slug=owner;q.dataset_slug=slug
        meta=client.datasets.dataset_api_client.get_dataset(q)
        versions=[dict(version=v.version_number,created=str(v.creation_date),notes=v.version_notes) for v in meta.versions]
        assert VERSION in [v["version"] for v in versions], "Pinned version unavailable"
        provenance=dict(dataset=DATASET,id=meta.id,requested_version=VERSION,current_version=meta.current_version_number,
                        versions=versions,license=meta.license_name,checked_utc=utc(),source_dataset_bytes=meta.total_bytes)
        (HERE/"dataset_metadata.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")
        manifest=specific_download(client,owner,slug,"MANIFEST_ANNOTATIONS.json",2 << 20)
        manifest_value=json.loads((DATA/"MANIFEST_ANNOTATIONS.json").read_text(encoding="utf-8"))
        expected=expected_hashes(manifest_value)
        SUMMARY["manifest"]=manifest;SUMMARY["manifest_expected_array_sha256"]=sorted(expected)
        print(json.dumps(dict(stage="download_start",dataset_version=VERSION,expected_file_bytes=EXPECTED_BYTES,targets=len(targets))),flush=True)
        receipt=specific_download(client,owner,slug,FILE,EXPECTED_BYTES+(16 << 20))
        SUMMARY["download"]=receipt
        if expected:assert receipt["file_sha256"] in expected,"Array hash does not match published manifest"
        SUMMARY["published_manifest_hash_verified"]=bool(expected)
        save_summary()

    scan_start=time.monotonic();scan_cpu=time.process_time()
    array=np.load(DATA/FILE,mmap_mode="r",allow_pickle=False)
    assert array.ndim==1 and array.shape==(105875489,) and array.dtype.kind=="S" and array.dtype.itemsize==14, "Unexpected NPY shape/dtype"
    SUMMARY["array"]=dict(shape=list(array.shape),dtype=str(array.dtype),nbytes=array.nbytes,header_bytes=(DATA/FILE).stat().st_size-array.nbytes,memmap=isinstance(array,np.memmap))
    target_array=np.asarray(targets,dtype=array.dtype);found=np.zeros(len(targets),dtype=bool);occurrences=np.zeros(len(targets),dtype=np.int64)
    last_report=scan_start;rows=0
    for offset in range(0,len(array),BLOCK_ROWS):
        assert time.monotonic()-scan_start<=SCAN_LIMIT,"Scan exceeded600s"
        block=array[offset:offset+BLOCK_ROWS]
        ix=np.searchsorted(target_array,block,side="left")
        valid=ix<len(target_array)
        candidate_positions=np.flatnonzero(valid)
        candidate_ix=ix[candidate_positions]
        matches=block[candidate_positions]==target_array[candidate_ix]
        hits=candidate_ix[matches]
        if len(hits):
            found[np.unique(hits)]=True;occurrences+=np.bincount(hits,minlength=len(targets))
        rows+=len(block);memory()
        if time.monotonic()-last_report>=20:
            print(json.dumps(dict(stage="scan",rows_scanned=rows,total_rows=len(array),found_targets=int(found.sum()),elapsed_s=round(time.monotonic()-scan_start,1))),flush=True);last_report=time.monotonic()
    elapsed=time.monotonic()-scan_start
    assert elapsed<=SCAN_LIMIT
    pq.write_table(pa.table({"raw_key14":targets,"in_pubchem_v13_raw_tier":found.tolist(),"matching_rows":occurrences.tolist()}),DATA/"target_membership.parquet",compression="zstd")
    SUMMARY.update(status="complete_raw_membership_only",finished_utc=utc(),rows_scanned=rows,
                   in_pubchem_raw_tier=int(found.sum()),outside_pubchem_raw_tier=int((~found).sum()),
                   matching_tier_rows=int(occurrences.sum()),scan_elapsed_seconds=round(elapsed,6),
                   scan_cpu_seconds=round(time.process_time()-scan_cpu,6),block_rows=BLOCK_ROWS,
                   total_elapsed_seconds=round(time.monotonic()-start,6),process_cpu_seconds=round(time.process_time()-cpu_start,6),
                   memory=memory(),data_storage_bytes=storage(),per_key_output_ignored=str((DATA/"target_membership.parquet").relative_to(ROOT)),
                   interpretation="Exact raw-key membership in version13 main tier only. Absence is not Cnatural; delta/growth, official identity, T and L remain unresolved.")
    save_summary()
    results=f'''G0 — FILTRO PUBCHEM DE MASSBANK2026.11
Estado: completado, pertenencia bruta exclusivamente.
Dataset: {DATASET}, versión{VERSION}, archivo{FILE}.
Claves objetivo únicas: {len(targets)}.
Presentes en el tier principal: {int(found.sum())}.
Ausentes de este archivo/version: {int((~found).sum())}.
Filas del tier escaneadas: {rows:,}; shape{array.shape}, dtype{array.dtype}.
SHA256 íntegro: {receipt['file_sha256']}.
Hash contrastado con manifiesto publicado: {bool(expected)}.
CPU1; scan{elapsed:.3f}s; picoRSS{SUMMARY['memory']['peak_working_set_bytes']:,}bytes.
Almacenamiento máximo observado{SUMMARY['peak_data_storage_bytes']:,}bytes (<4GiB).
CeroGPU, entrenamiento, notebook nuevo y envío a competencia.
No se imprimieron claves/SMILES. Resultados por clave sólo bajo data/ ignorado.

Esta intersección no certifica C natural, T ni L. Una ausencia en claves brutas
del tier principal puede aparecer en delta/growth, otros catálogos, o bajo la
normalización oficial. No se descargaron SMILES5.52GB, fingerprints ni pesos.
La versión13 corresponde al inventario B*; comparación con bytes montados de
su ejecución pendiente del recibo. No se afirma equivalencia histórica.
'''
    (HERE/"RESULTS.txt").write_text(results,encoding="utf-8")
    print(json.dumps({k:SUMMARY[k] for k in ("status","target_unique_keys","in_pubchem_raw_tier","outside_pubchem_raw_tier","rows_scanned","scan_elapsed_seconds")}),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        safe_error=re.sub(r"https?://\S+", "<redacted-url>", str(exc))[:500]
        SUMMARY.update(status="failed_or_blocked",failed_utc=utc(),error_type=type(exc).__name__,error=safe_error)
        save_summary()
        print(json.dumps(dict(status=SUMMARY["status"],error_type=SUMMARY["error_type"],error=SUMMARY["error"])),flush=True)
        raise

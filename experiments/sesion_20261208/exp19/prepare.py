"""Freeze blind positive candidate windows and their ICEBERG simulation batches."""

import json
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = Path(r"C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id")
RUNTIME = ROOT / "exp09/runtime"
BANK = ROOT / "exp01/data/ice"
PACKAGE = ROOT / "exp01/competition_candidate/audit"
PANELS = {
    "rypar": ROOT / "exp03/panel",
    "ciead": ROOT / "exp03/panel/ciead",
    "myco": ROOT / "exp07/myco_panel",
}
RUN = HERE / "run"
BATCH_SIZE = 1750

sys.path.insert(0, str(RUNTIME))
from sim_core import Catalogue, make_queries
from run import WEIGHTS


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen bytes changed for {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def blind_queries(panel):
    folder = PANELS[panel] / "blind"
    path = folder / "casmi_blind_panel.parquet"
    manifest = load_json(folder / "blind_manifest.json")
    if digest(path) != manifest["sha256"]:
        raise ValueError(f"Unexpected blind hash for {panel}")
    fields = ["molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
    rows = pq.read_table(path, columns=fields).to_pylist()
    for row in rows:
        row["inchikey14"] = row.pop("molecule_id")
        row["normalized_smiles"] = None
    queries, _ = make_queries(rows, REPO)
    if len(queries) != manifest["molecules"] or len(rows) != manifest["spectra"]:
        raise ValueError(f"Unexpected query count for {panel}")
    return queries, manifest


def metadata_catalogue():
    masses = np.load(BANK / "par_mass.npy", mmap_mode="r")
    offsets = np.load(BANK / "par_off.npy", mmap_mode="r")
    smiles = load_json(BANK / "par_smiles.json")
    if len(masses) != len(smiles) or len(offsets) != len(masses) + 1:
        raise ValueError("Parent catalogue arrays are misaligned")
    return Catalogue(masses, smiles, offsets, None, None)


def prepare():
    catalogue = metadata_catalogue()
    files = [Path(__file__), RUNTIME / "sim_core.py", RUNTIME / "run.py", RUNTIME / "simulate.py",
             HERE / "simulate_batches.py", PACKAGE / "ice_runner.py", PACKAGE / "public_weights_parity.json",
             *(BANK / name for name in ("par_mass.npy", "par_off.npy", "par_smiles.json"))]
    parity = load_json(PACKAGE / "public_weights_parity.json")["components"]
    for filename, expected in WEIGHTS.items():
        path = PACKAGE / "ckpt" / filename
        component = parity[path.stem]
        if digest(path) != expected or expected != component["kaggle_sha256"] or not (
            component["identical_weights"] and component["identical_hyper_parameters"]
        ):
            raise ValueError(f"Public-weight parity failed for {filename}")
        files.append(path)
    selection, stats, unique = {}, {}, set()
    for panel in PANELS:
        queries, stamp = blind_queries(panel)
        rows_by_id = {}
        for mid, (mass, views) in queries.items():
            indices = catalogue.window(mass) if np.isfinite(mass) and "pos" in views else np.empty(0, int)
            indices = indices[catalogue.offset[indices + 1] > catalogue.offset[indices]]
            rows_by_id[mid] = indices.tolist()
            unique.update(catalogue.smiles[row] for row in indices)
        selection[panel] = rows_by_id
        stats[panel] = dict(**stamp, positive_views=sum("pos" in views for _, views in queries.values()),
                            eligible_queries=sum(bool(rows) for rows in rows_by_id.values()),
                            eligible_query_rows=sum(map(len, rows_by_id.values())))
    write_json(RUN / "selection.json", selection)
    smiles = sorted(unique)
    batches = {}
    for i, start in enumerate(range(0, len(smiles), BATCH_SIZE)):
        path = RUN / "batches" / f"{i:03d}.json"
        write_json(path, smiles[start:start + BATCH_SIZE])
        batches[path.name] = dict(sha256=digest(path), structures=len(smiles[start:start + BATCH_SIZE]))
    receipt = dict(panels=stats, unique_smiles=len(smiles), batch_size=BATCH_SIZE, batches=batches,
                   selection_sha256=digest(RUN / "selection.json"),
                   files={path.relative_to(ROOT).as_posix(): digest(path) for path in files})
    write_json(RUN / "inference_freeze.json", receipt)
    print(json.dumps({"panels": stats, "unique_smiles": len(smiles), "batches": len(batches)}), flush=True)


if __name__ == "__main__":
    prepare()

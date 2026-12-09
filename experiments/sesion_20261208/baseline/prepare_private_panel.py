"""Prepare anonymous test-schema Tübingen spectra and a local answer key."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fpnet_assets/casmi26-v4b-models/code"))
from casmi import chem


@lru_cache(maxsize=None)
def raw_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def mgf_spectrum_metadata(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "BEGIN IONS":
            record = {}
        elif line == "END IONS":
            key = record["SPECTRUMID"]
            assert key not in rows
            rows[key] = record
        elif "=" in line:
            key, _, value = line.partition("=")
            if key in {"SPECTRUMID", "IONMODE", "COLLISION_ENERGY", "INSTRUMENT_MODEL", "ANALYZER"}:
                record[key] = value
    return rows


def make_panel(repo, external, upload, answers, dataset_id):
    RDLogger.DisableLog("rdApp.*")
    overlap = pd.read_parquet(external / "tuebingen_train_overlap.parquet")
    assert overlap.query_raw_key.is_unique and not overlap.in_train_metric.isna().any()
    selection = overlap.loc[~overlap.in_train_metric.fillna(True)].set_index("query_raw_key")
    if "in_train_raw" in selection:
        assert not selection.in_train_raw.any(), "The metric holdout also requires raw identity absence"
    assert selection.truth_metric_key.notna().all()
    metadata = mgf_spectrum_metadata(external / "tuebingen.mgf")
    grouped = defaultdict(list)
    excluded_adducts = Counter()
    for line in (external / "tuebingen_ms2.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = raw_key(row["smiles"])
        if key in selection.index:
            if row["adduct"] in chem.ADDUCTS:
                grouped[selection.loc[key, "truth_metric_key"]].append((key, row))
            else:
                excluded_adducts[row["adduct"]] += 1
    assert len(grouped) >= 30
    output, key_rows, used_adducts, polarities = [], [], Counter(), Counter()
    for official_key, group in sorted(grouped.items()):
        blind_id = "BT_" + token_hex(10)
        for j, (key, row) in enumerate(group, 1):
            meta = metadata[row["source_id"]]
            adduct = row["adduct"]
            polarity = meta["IONMODE"].lower()
            assert polarity in {"positive", "negative"}
            assert (chem.ADDUCTS[adduct][3] > 0) == (polarity == "positive")
            assert meta["ANALYZER"] == "Orbitrap" and meta["INSTRUMENT_MODEL"] == "Q Exactive HF"
            mz = np.array(row["mz"], dtype=np.float64)
            intensities = np.array(row["intensity"], dtype=np.float64)
            assert len(mz) and mz.shape == intensities.shape and np.isfinite(mz).all() and np.isfinite(intensities).all()
            base_peak = float(intensities.max())
            assert base_peak > 0
            spectrum_id = f"{blind_id}_S{j:03}"
            output.append(dict(molecule_id=blind_id, spectrum_id=spectrum_id, ms2_mzs=mz.tolist(),
                               ms2_normalized_intensities=(intensities / base_peak).tolist(), base_peak_intensity=base_peak,
                               adduct=adduct, ionization_mode=polarity, instrument_type="Orbitrap",
                               precursor_mz=row["precursor"], collision_energy_orig=meta.get("COLLISION_ENERGY"),
                               collision_energy_ev=[], collision_energy_orig_units=None))
            key_rows.append(dict(molecule_id=blind_id, spectrum_id=spectrum_id, source_id=row["source_id"],
                                 query_raw_key=key, truth_metric_key=official_key, truth_smiles=row["smiles"]))
            used_adducts[adduct] += 1
            polarities[polarity] += 1
    schema = pq.ParquetFile(repo / "data/test.parquet").schema_arrow.remove_metadata()
    assert set(schema.names) == set(output[0])
    upload.mkdir(parents=True, exist_ok=True)
    answers.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(output, schema=schema)
    data = upload / "casmi_blind_panel.parquet"
    pq.write_table(table, data, compression="zstd")
    assert pq.read_schema(data).equals(schema)
    payload_sha = sha256(data.read_bytes()).hexdigest()
    manifest = dict(sha256=payload_sha, molecules=len(grouped), spectra=len(output))
    (upload / "blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (upload / "dataset-metadata.json").write_text(json.dumps(
        {"id": dataset_id, "title": dataset_id.split("/", 1)[1], "licenses": [{"name": "other"}]}, indent=2) + "\n", encoding="utf-8")
    assert {p.name for p in upload.iterdir()} == {"casmi_blind_panel.parquet", "blind_manifest.json", "dataset-metadata.json"}
    pd.DataFrame(key_rows).to_parquet(answers / "key.parquet", index=False)
    audit = {**manifest, "raw_keys": len({r["query_raw_key"] for r in key_rows}),
             "excluded_unsupported_adduct_scans": excluded_adducts, "adducts": used_adducts,
             "polarity": polarities, "unencoded_energy_unit_scans": len(output),
             "selected_train_absent_metric_keys": int(selection.truth_metric_key.nunique()),
             "selected_without_supported_adduct": sorted(set(selection.truth_metric_key) - set(grouped)),
             "overlap_input_sha256": sha256((external / "tuebingen_train_overlap.parquet").read_bytes()).hexdigest()}
    (answers / "panel_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--external", required=True, type=Path)
    parser.add_argument("--upload", required=True, type=Path)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--dataset-id", required=True)
    args = parser.parse_args()
    make_panel(args.repo, args.external, args.upload, args.answers, args.dataset_id)

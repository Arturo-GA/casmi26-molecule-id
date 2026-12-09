"""Freeze an R10 cohort by reference membership and hash, and export blinded spectra."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent
COHORT_SALT = "CASMI0531-R10-extref-v1|"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def census_references(root, metric_key, target_keys, target_formulas):
    definitions = {
        "gnps": ("ext_meta.parquet", "normalized_smiles", "source_library"),
        "massbank": ("spectra.parquet", "smiles", "is_casmi_subset"),
        "delta": ("external_reference_spectra/external_delta.parquet", "smiles", None),
    }
    result, hashes = {}, {}
    @lru_cache(maxsize=None)
    def key(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or CalcMolFormula(mol) not in target_formulas:
            return None
        return metric_key(smiles)
    for source, (relative, smiles, flag) in definitions.items():
        path = root / relative
        hashes[source] = digest(path)
        rows = pd.read_parquet(path, columns=[smiles, flag] if flag else [smiles])
        if source == "gnps":
            rows = rows.loc[~rows[flag].str.contains("NIST", case=False, na=False)]
        if source == "massbank":
            rows = rows.loc[~rows[flag].astype(bool)]
        counts = Counter()
        for structure, n in rows[smiles].dropna().value_counts().items():
            candidate = key(structure)
            if candidate in target_keys:
                counts[candidate] += int(n)
        result[source] = counts
        print(f"{source}: {len(counts)} R10 identities present", flush=True)
    return result, hashes


def prepare(repo, historical, references, upload, local, dataset_id):
    sys.path.insert(0, str(repo / "tools"))
    from metric_key import metric_key

    historical_manifest = json.loads((historical / "panel_manifest.json").read_text(encoding="utf-8"))
    for name in ("labels.json", "queries.parquet"):
        assert digest(historical / name) == historical_manifest["files"][name], name
    labels = pd.DataFrame(json.loads((historical / "labels.json").read_text(encoding="utf-8")))
    groups = {r.molecule_id: r for r in labels.itertuples(index=False)}
    assert len(labels) == len(groups) == labels.key.nunique() == 512
    assert all(metric_key(r.smiles) == r.key for r in groups.values())
    formulas = {CalcMolFormula(Chem.MolFromSmiles(r.smiles)) for r in groups.values()}
    reference_counts, reference_hashes = census_references(references, metric_key, set(labels.key), formulas)
    scans = pq.read_table(historical / "queries.parquet").to_pandas()
    assert set(scans.molecule_id) == set(groups) and scans.spectrum_id.is_unique and len(scans) == 875
    preflight = []
    for historical_id, group in scans.groupby("molecule_id", sort=True):
        label = groups[historical_id]
        library_sources = sorted({r["usi"].split(":")[2] for r in label.records
                                  if r["usi"].startswith("mzspec:")})
        preflight.append(dict(historical_query_id=historical_id, truth_metric_key=label.key,
                              query_raw_key=Chem.MolToInchiKey(Chem.MolFromSmiles(label.smiles))[:14],
                              truth_smiles=label.smiles, historical_split=label.split,
                              source_libraries=";".join(library_sources), n_spectra=len(group),
                              polarity=";".join(sorted(set(group.ionization_mode))),
                              instrument=";".join(sorted(set(group.instrument_type.fillna("unknown")))),
                              gnps_rows=reference_counts["gnps"][label.key],
                              massbank_rows=reference_counts["massbank"][label.key],
                              delta_rows=reference_counts["delta"][label.key],
                              selection_hash=sha256((COHORT_SALT + label.key).encode()).hexdigest()))
    audit = pd.DataFrame(preflight)
    audit["reference_membership"] = audit[["gnps_rows", "massbank_rows", "delta_rows"]].sum(axis=1).gt(0)
    audit = audit.sort_values(["reference_membership", "selection_hash"], kind="stable").reset_index(drop=True)
    audit["selected"] = audit.index < 96
    chosen = audit[audit.selected].copy()
    assert len(chosen) == 96 and chosen.truth_metric_key.is_unique
    chosen["molecule_id"] = ["BT_" + token_hex(10) for _ in range(len(chosen))]
    assert chosen.molecule_id.is_unique
    id_map = dict(zip(chosen.historical_query_id, chosen.molecule_id, strict=True))
    output = scans.loc[scans.molecule_id.isin(id_map)].copy()
    output["molecule_id"] = output.molecule_id.map(id_map)
    output["spectrum_id"] = output.molecule_id + "_S" + (output.groupby("molecule_id").cumcount() + 1).map("{:03}".format)
    schema = pq.read_schema(repo / "data/test.parquet").remove_metadata()
    assert set(output.columns) == set(schema.names)
    upload.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    spectra_file = upload / "casmi_blind_panel.parquet"
    pq.write_table(pa.Table.from_pandas(output, schema=schema, preserve_index=False).replace_schema_metadata(None),
                   spectra_file, compression="zstd")
    manifest = dict(sha256=digest(spectra_file), molecules=len(chosen), spectra=len(output))
    (upload / "blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dataset = {"id": dataset_id, "title": dataset_id.split("/", 1)[1], "licenses": [{"name": "CC-BY-4.0"}]}
    (upload / "dataset-metadata.json").write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    assert {p.name for p in upload.iterdir()} == {spectra_file.name, "blind_manifest.json", "dataset-metadata.json"}
    chosen.to_parquet(local / "key.parquet", index=False)
    audit.to_csv(local / "reference_census.csv", index=False)
    by_blind_id = chosen.set_index("molecule_id")
    with (local / "r10_cohort.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in output.itertuples(index=False):
            label = by_blind_id.loc[row.molecule_id]
            scan = dict(smiles=label.truth_smiles, adduct=row.adduct, precursor=row.precursor_mz,
                        mz=row.ms2_mzs.tolist(), intensity=row.ms2_normalized_intensities.tolist(),
                        source_id=row.spectrum_id, historical_query_id=label.historical_query_id,
                        truth_metric_key=label.truth_metric_key, extlib_exact_identity=bool(label.reference_membership))
            handle.write(json.dumps(scan, separators=(",", ":")) + "\n")
    seal = {**manifest, "manifest_source": historical_manifest["source_url"],
            "source_license": historical_manifest["license"], "reference_sha256": reference_hashes,
            "r10_queries": len(audit), "r10_noreference": int((~audit.reference_membership).sum()),
            "selected_noreference": int((~chosen.reference_membership).sum()),
            "selected_positive_only": int((chosen.polarity == "positive").sum()),
            "selected_negative_only": int((chosen.polarity == "negative").sum()),
            "selected_both_polarities": int((chosen.polarity == "negative;positive").sum()),
            "selection": "exclude known-reference strata first; SHA256 on metric identity for within-stratum order",
            "cohort_sha256": digest(local / "key.parquet"), "external_jsonl_sha256": digest(local / "r10_cohort.jsonl"),
            "salt": COHORT_SALT}
    (local / "selection_audit.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(seal, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--upload", required=True, type=Path)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--dataset-id", required=True)
    args = parser.parse_args()
    prepare(args.repo, args.historical, args.references, args.upload, args.local, args.dataset_id)

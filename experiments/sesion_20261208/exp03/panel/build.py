"""Freeze measured standards after auditing CASMI train and replay references."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from secrets import token_hex
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import Table, array
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
sys.path.insert(0, str(WORKSPACE / "external"))
from check_train_overlap import REPO, compare_batch, heavy_formula, metric_key
from convert_nihnp import file_hash, read_mgf

ADDUCTS = {"[M+H]+": ("positive", 1.007276466621), "[M-H]-": ("negative", -1.007276466621)}
RY_URL = "https://zenodo.org/records/16762591/files/in-house_MSMS_library.mgf?download=1"
GNPS_URL = "https://library.gnps2.org/api/libraries"
REFERENCES = HERE.parents[1] / "baseline" / "replay_reference_census"
TRAIN = REPO / "data" / "train.parquet"
FEATURE_DESCRIPTION = {
    "rypar": "Source identifies a botanical isolation with NMR-confirmed structure.",
    "LEAFBOT": "Botanical reference standard deposited in LEAFBot as quality 1.",
    "PHENOLICSDB": "PhenolicsDB authentic botanical metabolite standard, GNPS quality 1.",
    "SUMNER": "MetaboBASE Plant library reference standard, GNPS quality 1.",
    "nihnp": "Authentic reference standard from the NIH NPAC ACONN natural-product collection.",
    "tuebingen": "Authentic reference standard from the Tübingen natural-product collection.",
    "ELIXDB-LICHEN-DATABASE": "Isolated lichen reference from the Jack Elix collection, structure validated at isolation, doi:10.1038/s41597-025-04488-w."
}
LICHEN_LIBRARY = "ELIXDB-LICHEN-DATABASE"
AROMATIC_ESTER = Chem.MolFromSmarts("[c]-[CX3](=[OX1])-[OX2]-[c]")


def read_rypar(path):
    with path.open(encoding="cp1252") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                metadata, masses, intensities = {}, [], []
            elif line == "END IONS":
                yield metadata, masses, intensities
            elif ":" in line:
                key, _, value = line.partition(":")
                metadata[key] = value.strip()
            elif line and line[0].isdigit():
                mass, intensity = map(float, line.split()[:2])
                if isfinite(mass) and isfinite(intensity) and mass > 0 and intensity > 0:
                    masses.append(mass)
                    intensities.append(intensity)


@lru_cache(maxsize=None)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is not None:
        return Chem.MolToInchiKey(mol), metric_key(smiles), heavy_formula(mol), Descriptors.ExactMolWt(mol)
    return "", None, None, None


def input_scans(source, external_input=None):
    if external_input is not None:
        with external_input.open(encoding="utf-8-sig") as handle:
            for line in handle:
                item = json.loads(line)
                row = {field: item[field] for field in ("smiles", "adduct", "precursor", "mz", "intensity", "source_id")}
                metadata = {field: item.get(field) for field in ("name", "origin", "inchikey", "instrument", "collision_energy")}
                if metadata["collision_energy"] is not None:
                    metadata["collision_energy"] = str(metadata["collision_energy"])
                yield row, metadata
        return
    if source in {"nihnp", "tuebingen"}:
        root = WORKSPACE / "external"
        path = root / f"{source}_ms2.jsonl"
        manifest_path = root / ("nihnp_ms2_manifest.json" if source == "nihnp" else "tuebingen_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert file_hash(path, "sha256") == manifest["output"]["sha256"]
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            yield row, {}
        return
    if source == "rypar":
        path = HERE / "raw" / "rypar.mgf"
        assert file_hash(path, "md5") == "cfd02785d4c7400fdd06f59fb4580112"
        for metadata, mz, intensity in read_rypar(path):
            if (metadata.get("MSLEVEL") != "2" or not metadata.get("COMPOUND_CLASS", "").startswith("Isolated from ")
                    or "Isolated and confirmed by NMR" not in metadata.get("COMMENT", "")):
                continue
            row = dict(smiles=metadata.get("SMILES"), adduct=metadata.get("ADDUCT"), precursor=metadata.get("PEPMASS"),
                       mz=mz, intensity=intensity, source_id=metadata["FEATURE_ID"])
            yield row, dict(name=metadata["NAME"], origin=metadata["COMPOUND_CLASS"],
                            inchikey=metadata["INCHIKEY"], instrument=metadata["INSTRUMENT"],
                            collision_energy=metadata.get("COLLISION_ENERGY"))
        return
    for metadata, mz, intensity in read_mgf(HERE / "raw" / f"{source}.mgf"):
        identifier = metadata["SPECTRUMID"]
        if metadata.get("MSLEVEL") != "2":
            continue
        if source == LICHEN_LIBRARY:
            # Original accession range in Bracegirdle et al. Contains curated GNPS silver spectra.
            if not ("CCMSLIB00012718462" <= identifier <= "CCMSLIB00012718995"
                    and metadata.get("LIBRARYQUALITY") == "2"):
                continue
            mol = Chem.MolFromSmiles(metadata.get("SMILES") or "")
            if mol is None or not mol.HasSubstructMatch(AROMATIC_ESTER):
                continue
        elif metadata.get("LIBRARYQUALITY") != "1":
            continue
        row = dict(smiles=metadata.get("SMILES"), adduct=metadata.get("ADDUCT"),
                   precursor=metadata.get("PEPMASS_EXPERIMENTAL"), mz=mz, intensity=intensity,
                   source_id=metadata["SPECTRUMID"])
        yield row, dict(name=metadata.get("PREFERRED_NAME") or metadata.get("NAME"),
                        inchikey=metadata.get("INCHIAUX"), instrument=metadata.get("ANALYZER"),
                        collision_energy=metadata.get("COLLISION_ENERGY"))


def collect(sources, inputs=None, prior_audits=None):
    scans, stats, formulas = defaultdict(list), {}, defaultdict(set)
    for source in sources:
        counts = Counter()
        seen = set()
        for row, metadata in input_scans(source, (inputs or {}).get(source)):
            counts["eligible_provenance"] += 1
            assert row["source_id"] not in seen, row["source_id"]
            seen.add(row["source_id"])
            if row["adduct"] not in ADDUCTS:
                counts["unsupported_adduct"] += 1
                continue
            if prior_audits and source in prior_audits:
                mol = Chem.MolFromSmiles(row["smiles"]) if row["smiles"] else None
                entry = prior_audits[source].get(Chem.MolToInchiKey(mol)[:14]) if mol is not None else None
                if entry is None or entry["in_train_metric"]:
                    counts["not_train_absent_in_prior_census"] += 1
                    continue
            raw, key, formula, exact_mass = structure(row["smiles"])
            published_key = metadata.get("inchikey")
            if not key or (published_key and published_key != "N/A" and raw[:14] != published_key[:14]):
                counts["invalid_or_discordant_label"] += 1
                continue
            precursor = float(row["precursor"] or 0)
            theoretical = exact_mass + ADDUCTS[row["adduct"]][1]
            if not (isfinite(precursor) and precursor > 0 and abs(precursor / theoretical - 1) <= 50e-6):
                counts["missing_or_mass_discordant"] += 1
                continue
            peaks = [(mass, intensity) for mass, intensity in zip(row["mz"], row["intensity"], strict=True)
                     if isfinite(mass) and isfinite(intensity) and mass > 0 and intensity > 0]
            if not any(mass < precursor - 1.5 for mass, _ in peaks):
                counts["no_usable_fragment"] += 1
                continue
            row["mz"], row["intensity"] = [list(values) for values in zip(*peaks)]
            row["precursor"] = precursor
            formulas[formula].add(key)
            scans[key].append((source, row, metadata, raw[:14]))
            counts["usable_scans"] += 1
        counts["distinct_usable_keys"] = sum(any(s == source for s, *_ in entries) for entries in scans.values())
        stats[source] = dict(counts)
    return scans, stats, formulas


def train_census(formulas, scans):
    table = pq.read_table(TRAIN, columns=["normalized_smiles", "inchikey14"], use_threads=False)
    structures = pc.unique(table["normalized_smiles"]).drop_null().to_pylist()
    train_smiles = set(structures)
    matches = {key for key, entries in scans.items() if any(row["smiles"] in train_smiles for _, row, _, _ in entries)}
    exact_smiles_matches = len(matches)
    expected = defaultdict(set)
    for key, entries in scans.items():
        if key not in matches:
            for _, _, _, raw in entries:
                expected[raw].add(key)
    if expected:
        raw_filter = pc.is_in(table["inchikey14"], value_set=array(list(expected), type=table["inchikey14"].type))
        raw_matches = table.filter(raw_filter)
        candidate_pairs = zip(raw_matches["normalized_smiles"].to_pylist(),
                              raw_matches["inchikey14"].to_pylist(), strict=True)
        for smiles, raw in set(candidate_pairs):
            if expected[raw] - matches:
                canonical_key = metric_key(smiles)
                if canonical_key in expected[raw]:
                    matches.add(canonical_key)
    same_raw_confirmed = len(matches) - exact_smiles_matches
    formulas = {formula: keys - matches for formula, keys in formulas.items() if keys - matches}
    invalid = screened = failed_keys = 0
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(compare_batch, structures[i:i + 4096], formulas)
                for i in range(0, len(structures), 4096)]
        for job in jobs:
            keys, n_invalid, n_screened, n_failed = job.result()
            matches.update(keys)
            invalid += n_invalid
            screened += n_screened
            failed_keys += n_failed
    assert not (invalid or failed_keys), (invalid, failed_keys)
    return matches, dict(distinct_smiles=len(structures), exact_smiles_matches=exact_smiles_matches,
                         same_raw_confirmed=same_raw_confirmed, formula_pass=screened,
                         invalid_smiles=invalid, failed_metric_keys=failed_keys)


def reference_census(formulas):
    definitions = {
        "gnps": ("ext_meta.parquet", "normalized_smiles", "source_library"),
        "massbank": ("spectra.parquet", "smiles", "is_casmi_subset"),
        "delta": ("external_reference_spectra/external_delta.parquet", "smiles", None),
    }
    counts = defaultdict(Counter)
    hashes = {}
    for source, (relative, smiles_column, flag) in definitions.items():
        path = REFERENCES / relative
        hashes[relative] = file_hash(path, "sha256")
        fields = [smiles_column] + ([flag] if flag else [])
        grouped = Counter((r[smiles_column], r.get(flag)) for r in pq.read_table(path, columns=fields).to_pylist())
        invalid = 0
        for (smiles, library), rows in grouped.items():
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None:
                invalid += rows
                continue
            possible = formulas.get(heavy_formula(mol))
            if not possible:
                continue
            key = metric_key(smiles)
            assert key, smiles
            if key in possible:
                counts[key][source] += rows
                if not ((source == "gnps" and "NIST" in (library or "").upper()) or
                        (source == "massbank" and library)):
                    counts[key][f"{source}_r10_active"] += rows
        print(f"Reference {source}: {invalid} rows lacking readable SMILES", flush=True)
    return counts, hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--exclude-labels", type=Path, action="append", default=[],
                        help="Exclude canonical identities from an already frozen panel.")
    parser.add_argument("--external-jsonl", nargs=4, metavar=("SOURCE", "PATH", "URL", "EVIDENCE"),
                        help="Supply a provenance-screened measured source in the Exp01 schema.")
    parser.add_argument("--references-new-only", action="store_true", help="Census references only for train-absent queries.")
    parser.add_argument("--reserve-previous-censuses", action="store_true", help="Prescreen NIHNP and Tübingen using the prior published train censuses before rechecking.")
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()
    inputs, extra_urls, evidence = {}, {}, dict(FEATURE_DESCRIPTION)
    if args.external_jsonl:
        name, path, url, provenance = args.external_jsonl
        inputs[name], extra_urls[name], evidence[name] = Path(path), url, provenance
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    blind = output / "blind"
    blind.mkdir(exist_ok=True)
    if (output / "manifest.json").exists():
        raise ValueError("Panel already frozen")

    audit_paths = {}
    prior_audits = {}
    if args.reserve_previous_censuses:
        external = WORKSPACE / "external"
        audit_paths = {"nihnp": external / "train_overlap.parquet", "tuebingen": external / "tuebingen_train_overlap.parquet"}
        assert set(args.sources) <= audit_paths.keys()
        prior_audits = {source: {row["query_raw_key"]: row for row in pq.read_table(path).to_pylist()}
                        for source, path in audit_paths.items()}
    scans, stats, formulas = collect(args.sources, inputs, prior_audits)
    excluded = {row["key"] for path in args.exclude_labels
                for row in json.loads(path.read_text(encoding="utf-8"))}
    print(json.dumps(stats, indent=2), flush=True)
    train, train_stats = train_census(formulas, scans)
    print(f"Train: {len(train)} distinct matches, {train_stats}", flush=True)
    reference_formulas = ({formula: keys - train for formula, keys in formulas.items() if keys - train}
                          if args.references_new_only else formulas)
    references, reference_hashes = reference_census(reference_formulas)
    rank = {source: i for i, source in enumerate(args.sources)}
    audit, labels, scan_output, queries = [], [], [], []
    for key, entries in sorted(scans.items()):
        entries.sort(key=lambda entry: (rank[entry[0]], entry[1]["source_id"]))
        source, first, meta, raw = entries[0]
        represented_by = sorted({entry[0] for entry in entries})
        is_novel = key not in train and not references[key] and key not in excluded
        audit.append(dict(key=key, source=source, sources=represented_by, representative_id=first["source_id"],
                          all_scan_count=len(entries), in_train=key in train,
                          reference_rows=(None if args.references_new_only and key in train else dict(references[key])),
                          in_prior_frozen_panel=key in excluded,
                          selected=is_novel))
        if not is_novel:
            continue
        molecule_id = f"BT_{token_hex(10)}"
        label = dict(molecule_id=molecule_id, key=key, truth_metric_key=key, query_raw_key=raw,
                     smiles=first["smiles"], name=meta.get("name"), source=source,
                     origin=meta.get("origin"), np_evidence=evidence[source], records=[])
        polarities = set()
        for entry_source, row, metadata, _ in entries:
            polarity = ADDUCTS[row["adduct"]][0]
            if entry_source != source or polarity in polarities:
                continue
            polarities.add(polarity)
            spectrum_id = f"{molecule_id}_S{len(polarities):03}"
            label["records"].append(dict(spectrum_id=spectrum_id, source_id=row["source_id"],
                                         adduct=row["adduct"], ionization_mode=polarity))
            scan_output.append(row)
            peak = max(row["intensity"])
            queries.append(dict(molecule_id=molecule_id, spectrum_id=spectrum_id, ms2_mzs=row["mz"],
                                ms2_normalized_intensities=[v / peak for v in row["intensity"]],
                                base_peak_intensity=peak, adduct=row["adduct"], ionization_mode=polarity,
                                instrument_type=metadata.get("instrument"), precursor_mz=row["precursor"],
                                collision_energy_orig=metadata.get("collision_energy"),
                                collision_energy_ev=None, collision_energy_orig_units=None))
        labels.append(label)

    schema = pq.read_schema(REPO / "data" / "test.parquet").remove_metadata()
    assert len({item["molecule_id"] for item in labels}) == len(labels)
    assert len({item["source_id"] for item in scan_output}) == len(scan_output)
    assert not queries or set(queries[0]) == set(schema.names)
    blind_path = blind / "casmi_blind_panel.parquet"
    pq.write_table(Table.from_pylist(queries, schema=schema), blind_path, compression="zstd")
    write_json(blind / "blind_manifest.json", dict(sha256=file_hash(blind_path, "sha256"),
                                                  molecules=len(labels), spectra=len(queries)))
    write_json(output / "labels.json", labels)
    write_json(output / "overlap_census.json", audit)
    with (output / "scans.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in scan_output:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    urls = {"rypar": RY_URL, "nihnp": "https://zenodo.org/records/21105617",
            "tuebingen": f"{GNPS_URL}/TUEBINGEN-NATURAL-PRODUCT-COLLECTION/mgf", **extra_urls}
    source_inputs = {}
    for source in args.sources:
        path = inputs.get(source)
        if path is None:
            path = (WORKSPACE / "external" / f"{source}_ms2.jsonl" if source in {"nihnp", "tuebingen"}
                    else HERE / "raw" / f"{source}.mgf")
        source_inputs[source] = dict(url=urls.get(source, f"{GNPS_URL}/{source}/mgf"),
                                     sha256=file_hash(path, "sha256"), evidence=evidence[source])
    files = ["labels.json", "scans.jsonl", "overlap_census.json", "blind/casmi_blind_panel.parquet",
             "blind/blind_manifest.json"]
    manifest = dict(
        sources=source_inputs, source_precedence=args.sources, source_screening=stats, rdkit=rdBase.rdkitVersion,
        selection="Keep all standard labels missing from official canonical CASMI train and three exact reference files, "
                  "with first source by fixed input order, then first accession by string per supported polarity, "
                  "with a numeric positive experimental precursor within 50 ppm of the assigned ion and at least one fragment below precursor minus 1.5 Da. "
                  "No model results or candidate catalogs were used.",
        train_census=dict(train_stats, file_sha256=file_hash(TRAIN, "sha256")),
        reference_file_sha256=reference_hashes, molecules=len(labels), spectra=len(queries),
        reference_scope="train-absent labels" if args.references_new_only else "all usable labels",
        canonical_source_labels=len(scans), in_train=len(train), in_reference=sum(bool(v) for v in references.values()),
        panel_by_source=dict(Counter(label["source"] for label in labels)),
        files={name: file_hash(output / name, "sha256") for name in files},
    )
    if args.exclude_labels:
        manifest["prior_frozen_labels_sha256"] = {
            path.parent.name: file_hash(path, "sha256") for path in args.exclude_labels}
    if audit_paths:
        manifest["previous_train_census_sha256"] = {path.name: file_hash(path, "sha256") for path in audit_paths.values()}
    if LICHEN_LIBRARY in args.sources:
        manifest["lichen_selection"] = "Paper accession range CCMSLIB00012718462–CCMSLIB00012718995, GNPS " \
                                       "quality 2, aromatic ester substructure [c]-[CX3](=[OX1])-[OX2]-[c]."
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

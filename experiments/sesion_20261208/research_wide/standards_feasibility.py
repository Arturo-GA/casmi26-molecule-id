"""Screen public paired natural-product standards using only archive indices and metadata."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from coverage_trace import INPUTS, POOL, ROOT, load_json, sha256


FILES = ROOT / "research_wide/standards_sources"
OOXML = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def xlsx_rows(path):
    with ZipFile(path) as archive:
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(x.itertext()) for x in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", OOXML)]
        else:
            strings = []
        for row in ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml")).findall(".//m:sheetData/m:row", OOXML):
            values = {}
            for cell in row.findall("m:c", OOXML):
                value = cell.find("m:v", OOXML)
                text = value.text if value is not None else "".join(cell.itertext())
                column = re.sub(r"[0-9]+$", "", cell.get("r", ""))
                values[column] = strings[int(text)] if cell.get("t") == "s" else text
            yield values


def name_key(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value.casefold()) if c.isalnum())


def match_archive(prefix, table_name):
    index = next(FILES.glob(f"zip_index_15503081_{prefix}*.json"))
    archive = load_json(index)
    pattern = r"[A-Za-z]{2}[0-9]{2}"
    mzml_by_id = defaultdict(list)
    for member in archive["members"]:
        path = Path(member["name"])
        match = re.search(pattern, path.stem)
        if path.suffix.casefold() == ".mzml" and match:
            mzml_by_id[match.group(0).upper()].append(member)
    table = FILES / table_name
    records = [row for row in xlsx_rows(table) if re.fullmatch(pattern, row.get("A", ""))]
    if len({r["A"] for r in records}) != len(records) or set(mzml_by_id) != {r["A"] for r in records}:
        raise ValueError(f"Acquisition file IDs and metadata disagree for {prefix}")
    return [{"sample_id": row["A"], "name": row["B"], "formula": row["D"],
             "exact_mass_label": float(row["E"]), "mzml_count": len(mzml_by_id[row["A"]])}
            for row in records], {"metadata_sha256": sha256(table), "archive_index_sha256": sha256(index),
                                    "public_time": "2025", "archive": archive["source"]}


def resolve_by_coconut(samples):
    target_keys = {(name_key(row["name"]), row["formula"]) for row in samples}
    out = defaultdict(set)
    with ZipFile(INPUTS / "coconut_csv_lite-12-2026.zip") as archive, archive.open("coconut_csv_lite-12-2026.csv") as handle:
        for b in pd.read_csv(handle, chunksize=80_000, usecols=["name", "molecular_formula", "canonical_smiles"]):
            for r in b.dropna().itertuples(index=False):
                match = (name_key(r.name), r.molecular_formula)
                if match in target_keys:
                    out[match].add(r.canonical_smiles)
    return out


def authoritative_structures():
    archive_path = FILES / "mfsa_known_structures.zip"
    if not archive_path.is_file():
        return {}, {}
    with ZipFile(archive_path) as archive:
        member = next(n for n in archive.namelist() if n.endswith("/in-house58.csv"))
        with archive.open(member) as handle:
            rows = pd.read_csv(handle, encoding="utf-8-sig")
    structures = {}
    for name, formula, smiles in rows[["Compound Name", "Molecular Formula", "SMILES"]].itertuples(index=False, name=None):
        sample_id, compound = name.split("_", 1)
        structures[sample_id] = {"name": compound, "formula": formula, "smiles": smiles}
    return structures, {"archive_sha256": sha256(archive_path), "member": member, "entries": len(rows)}


def reference_keys():
    train = pd.read_parquet(ROOT / "baseline/replay_reference_census/spectra.parquet")
    ext = pd.read_parquet(ROOT / "baseline/replay_reference_census/ext_meta.parquet")
    known = {r for panel in ("exp03/panel/labels.json", "exp03/panel/ciead/labels.json", "exp07/myco_panel/labels.json")
             for row in load_json(ROOT / panel) for r in (row["truth_metric_key"], row["query_raw_key"])}
    def extract(frame):
        columns = frame.columns.intersection(["key", "inchikey14", "ik14", "inchikey", "InChIKey"])
        if not len(columns):
            raise ValueError(f"Reference key column unavailable in {list(frame.columns)}")
        return set().union(*(set(frame[c].dropna().str.slice(0, 14)) for c in columns))
    return {"train_spectral_archive_raw_index": extract(train),
            "extlib_spectral_archive_raw_index": extract(ext), "prior_public_panel_labels": known}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-repo", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key, plain_key

    RDLogger.DisableLog("rdApp.*")
    cohorts = [match_archive("daphnane", "daphnanes metadata.xlsx"),
               match_archive("limonoid", "limonoids metadata.xlsx")]
    samples = [row for rows, _ in cohorts for row in rows]
    resolved = resolve_by_coconut(samples)
    authored, authored_receipt = authoritative_structures()
    base = pd.read_parquet(INPUTS / POOL, columns=["key", "mass", "formula", "smiles", "src"])
    core_mass = np.load(INPUTS / "casmi26-pubchem-tier/pc_mass.npy", mmap_mode="r", allow_pickle=False)
    core_key = np.load(INPUTS / "pc_ik14.npy", mmap_mode="r", allow_pickle=False)
    refs = reference_keys()
    counts = Counter()
    audited = []
    unique, clean, novel = set(), set(), set()
    for row in samples:
        lookup = (name_key(row["name"]), row["formula"])
        author_row = authored.get(row["sample_id"])
        author_name = bool(author_row and name_key(author_row["name"]) == lookup[0])
        def matches_published_mass(smiles):
            molecule = Chem.MolFromSmiles(smiles)
            return molecule is not None and abs(rdMolDescriptors.CalcExactMolWt(molecule) / row["exact_mass_label"] - 1) <= 10e-6
        author_mass = bool(author_row and matches_published_mass(author_row["smiles"]))
        author_smiles = {author_row["smiles"]} if author_name and author_mass else set()
        coconut_smiles = resolved.get(lookup, set())
        smiles = author_smiles or {s for s in coconut_smiles if matches_published_mass(s)}
        keys = {value for s in smiles if (value := metric_key(s))}
        result = {"sample_id": row["sample_id"], "mzml_count": row["mzml_count"],
                  "authors_sample_id_and_name_unique": bool(author_smiles) and len(keys) == 1,
                  "author_formula_disagrees_metadata": bool(author_row and author_row["formula"] != row["formula"]),
                  "author_name_disagrees_metadata": bool(author_row and not author_name),
                  "author_mass_disagrees_metadata": bool(author_row and not author_mass),
                  "coconut_name_and_formula_unique": len({metric_key(s) for s in coconut_smiles} - {None}) == 1,
                  "any_unique_structure": len(keys) == 1}
        if len(keys) == 1:
            key = keys.pop()
            unique.add(key)
            raw_keys = {plain_key(s) for s in smiles} | {key}
            # Include all same-formula main-pool identities within 30 ppm of the published mass.
            source_formula = author_row["formula"] if author_smiles else row["formula"]
            g = base.loc[(base.formula == source_formula) & (np.abs(base.mass / row["exact_mass_label"] - 1) <= 30e-6)]
            g = g.loc[g.smiles.map(metric_key) == key]
            lo, hi = np.searchsorted(core_mass, [row["exact_mass_label"] * 0.99997, row["exact_mass_label"] * 1.00003])
            result["in_frozen_main_pool"] = not g.empty or bool(base.key.isin(raw_keys).any())
            result["in_frozen_main_train"] = bool(g.src.isin((1, 3)).any() or (base.key.isin(raw_keys) & base.src.isin((1, 3))).any())
            result["in_frozen_pubchem_window_raw"] = any(np.any(core_key[lo:hi] == k.encode("ascii")) for k in raw_keys if k)
            result.update({name: bool(raw_keys & keys) for name, keys in refs.items()})
            result["no_indexed_structure_exposure"] = not any(result[name] for name in (
                "in_frozen_main_train", "train_spectral_archive_raw_index", "extlib_spectral_archive_raw_index", "prior_public_panel_labels"))
            result["outside_catalogues_and_reference_indices"] = result["no_indexed_structure_exposure"] and not (
                result["in_frozen_main_pool"] or result["in_frozen_pubchem_window_raw"])
            if result["no_indexed_structure_exposure"]:
                clean.add(key)
            if result["outside_catalogues_and_reference_indices"]:
                novel.add(key)
        audited.append(result)
        counts.update(k for k, value in result.items() if isinstance(value, bool) and value)
    output = {"n": len(samples), "counts": dict(counts), "unique_identities": len(unique),
              "unique_no_indexed_structure_exposure": len(clean), "unique_outside_catalogues": len(novel),
              "cohort_receipts": [receipt for _, receipt in cohorts], "authored_structures": authored_receipt,
              "metadata_join": "author sample ID and normalized name, otherwise current COCONUT name/formula; 10 ppm structural mass check and CASMI metric deduplication",
              "references_are_key_only": True, "rows": audited}
    (FILES / "mfsa_feasibility.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("n", "counts", "unique_identities", "unique_no_indexed_structure_exposure",
                                                    "unique_outside_catalogues", "metadata_join")}, indent=2))


if __name__ == "__main__":
    main()

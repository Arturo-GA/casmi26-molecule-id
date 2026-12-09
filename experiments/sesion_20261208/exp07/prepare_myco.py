"""Screen experimentally deposited MycoMSBase spectra for the prospective panel."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from rdkit import rdBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp03" / "panel"))
from build import structure

ATLAS_MD5 = "0466334cd10ade6644f5e41ed0878587"
HZI = "Helmholtz Centre for Infection Research (HZI)"
METABOSCAPE = "Converted from Bruker MetaboScape .library export"
DOI_PATTERN = re.compile(r"10\.\d{4,9}/\S+")


def doi(value):
    return (value or "").strip().lower().removeprefix("doi:")


def input_atlas(path):
    assert hashlib.md5(path.read_bytes()).hexdigest() == ATLAS_MD5, "Incomplete NPAtlas export"
    result = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            reference = doi(row.get("original_reference_doi"))
            if row.get("origin_type") == "Fungus" and DOI_PATTERN.fullmatch(reference):
                result[row["compound_inchikey"][:14]].append(reference)
    return result


def convert(path, atlas, primary):
    counts = Counter()
    scans, provenance = [], {}
    for record in sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda row: row["accession"]):
        counts["source_records"] += 1
        compound = record["compound"]
        ms = record["acquisition"]["mass_spectrometry"]
        comments = {value["value"] for value in record["comments"]}
        focus = {value["subtag"]: value["value"] for value in record["mass_spectrometry"]["focused_ion"]}
        publication = doi(record.get("publication"))
        if (record["deprecated"] or record["copyright"] != HZI or record["license"] != "CC BY"
                or record["date"]["created"][:4] != "2026" or METABOSCAPE not in comments
                or not DOI_PATTERN.fullmatch(publication) or not record["species"].get("name")):
            counts["unconfirmed_institutional_acquisition"] += 1
            continue
        if ms["ms_type"] != "MS2" or ms["ion_mode"] != "POSITIVE" or focus.get("PRECURSOR_TYPE") != "[M+H]+":
            counts["outside_protonated_positive_ms2"] += 1
            continue
        accession = record["accession"]
        published = next((link["identifier"] for link in compound["link"] if link["database"] == "INCHIKEY"), "")
        raw, key, _, _ = structure(compound["smiles"])
        if not key or not published or raw[:14] != published[:14]:
            counts["no_concordant_structure"] += 1
            continue
        isolation_dois = set(atlas.get(raw[:14], ()))
        checked = primary.get(raw[:14])
        if checked and checked["doi"] == publication and checked["name"] == compound["names"][0]:
            isolation_dois.add(publication)
        isolation_dois = sorted(isolation_dois)
        if not isolation_dois:
            counts["no_corroborated_fungal_isolation"] += 1
            continue
        peaks = record["peak"]["peak"]["values"]
        ce = next((item["value"] for item in ms["subtags"] if item["subtag"] == "COLLISION_ENERGY"), None)
        scans.append(dict(smiles=compound["smiles"], adduct="[M+H]+", precursor=float(focus["PRECURSOR_M/Z"]),
                          mz=[peak["mz"] for peak in peaks], intensity=[peak["intensity"] for peak in peaks],
                          source_id=accession, name=compound["names"][0], origin=record["species"]["name"],
                          inchikey=published, instrument=record["acquisition"]["instrument"], collision_energy=ce))
        provenance[accession] = dict(inchikey=published, deposit_reference_doi=publication,
                                    primary_isolation_dois=isolation_dois, doi_concordant=publication in isolation_dois)
        counts["screened_records"] += 1
    return scans, provenance, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--primary-literature", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    args = parser.parse_args()
    rdBase.DisableLog("rdApp.warning")
    manual = json.loads(args.primary_literature.read_text(encoding="utf-8"))
    scans, provenance, counts = convert(args.records, input_atlas(args.atlas), manual)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in scans), encoding="utf-8")
    args.provenance.write_text(json.dumps({"counts": counts, "records": provenance}, indent=2) + "\n", encoding="utf-8")
    print(dict(counts))


if __name__ == "__main__":
    main()

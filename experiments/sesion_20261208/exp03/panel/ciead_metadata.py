"""Cross-check original CIeaD spectral labels against the purchased standards."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parent / "raw" / "ciead"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
S1_LABEL = "List of 2,803 compounds purchased from MedChemExpress"
S2_LABEL = "2,305 phytochemicals included in the CIeaD library"


def normalize_name(name):
    readable = ''.join(char for char in unicodedata.normalize("NFC", name) if unicodedata.category(char) != "Cf")
    return " ".join(readable.casefold().split())


def rows(archive, filename, strings):
    root = ElementTree.fromstring(archive.read(filename))
    for row in root.findall(".//x:row", NS):
        fields = {}
        for cell in row.findall("x:c", NS):
            val = cell.find("x:v", NS)
            if val is None or val.text is None:
                continue
            col = re.match(r"[A-Z]+", cell.attrib["r"]).group()
            fields[col] = strings[int(val.text)] if cell.get("t") == "s" else val.text
        yield int(row.attrib["r"]), fields


def structure_key(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToInchiKey(mol) if mol is not None else None


def main():
    RDLogger.DisableLog("rdApp.*")
    book = ROOT / "authentic_standards.xlsx"
    with book.open("rb") as f:
        sha256 = file_digest(f, "sha256").hexdigest()
    with ZipFile(book) as archive:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(n.text or "" for n in si.findall(".//x:t", NS)) for si in root]
        purchased = list(rows(archive, "xl/worksheets/sheet3.xml", strings))
        measured = list(rows(archive, "xl/worksheets/sheet4.xml", strings))
    assert S1_LABEL in purchased[0][1]["A"] and S2_LABEL in measured[0][1]["A"]

    by_name, by_cas = defaultdict(list), defaultdict(list)
    for number, fields in purchased:
        if number < 5 or not fields.get("B") or not fields.get("C"):
            continue
        name, cas, smiles = fields["C"], fields.get("E", "").strip(), fields.get("Q", "")
        record = dict(s1_row=number, catalog_number=fields["B"], purchase_name=name, cas=cas, s1_smiles=smiles,
                      s1_inchikey=structure_key(smiles), batch_number=fields.get("O"), source_type=fields.get("I"))
        by_name[normalize_name(name)].append(record)
        if cas:
            by_cas[cas].append(record)

    stats = Counter()
    selected = defaultdict(list)
    for number, fields in measured:
        if number < 5 or not fields.get("A"):
            continue
        stats["measured_rows"] += 1
        name, cas, smiles = fields["A"], fields.get("C", "").strip(), fields.get("G", "")
        normal = normalize_name(name)
        inchikey = structure_key(smiles)
        if not inchikey:
            stats["invalid_s2_structure"] += 1
            continue
        matches = [record for record in by_name[normal] if record["s1_inchikey"] == inchikey and
                   (not record["cas"] or not cas or record["cas"] == cas)]
        method = "exact_name_and_full_inchikey"
        if not matches and cas and not by_name[normal]:
            # Fallback is a unique catalog identity with agreement in both CAS and full InChIKey.
            matches = [record for record in by_cas[cas] if record["s1_inchikey"] == inchikey]
            method = "exact_cas_and_full_inchikey"
        if len({record["catalog_number"] for record in matches}) != 1:
            stats["missing_or_ambiguous_purchase_match"] += 1
            continue
        purchase = min(matches, key=lambda r: r["s1_row"])
        stats[method] += 1
        selected[normal].append(dict(name=name, name_normalized=normal, smiles=smiles, inchikey=inchikey,
                                     formula=fields.get("F"), cas=cas, s2_row=number, adduct_reported=None,
                                     purchase_match=method, **{k: v for k, v in purchase.items() if k != "cas"}))

    result = []
    for name, records in sorted(selected.items()):
        if len({record["inchikey"] for record in records}) == 1:
            result.append(min(records, key=lambda r: r["s2_row"]))
        else:
            stats["ambiguous_measured_names"] += 1
    path = ROOT / "crosswalk.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in result:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = dict(source_url="https://doi.org/10.1021/jasms.5c00329.s002", source_sha256=sha256,
                   crosswalk=len(result), **stats)
    with path.open("rb") as f:
        summary["crosswalk_sha256"] = file_digest(f, "sha256").hexdigest()
    (ROOT / "crosswalk_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

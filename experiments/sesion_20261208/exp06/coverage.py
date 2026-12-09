"""Audit exact CASMI structures in provenance-bearing experimental spectral exports."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import requests
from rdkit import Chem

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "exp03" / "panel"
sys.path.insert(0, str(HERE.parent / "external"))
from check_train_overlap import heavy_formula, metric_key

FRAGHUB = "https://zenodo.org/api/records/15421997/files/output_FragHub_1_3_1_May2025.zip/content"
ADDUCTS = {"[M+H]+", "[M-H]-"}


class RangeFile(io.RawIOBase):
    """Read a public ZIP in 32 MiB blocks and validate every requested Content-Range."""

    def __init__(self, url):
        self.url = url
        self.client = requests.Session()
        self.client.headers["Accept-Encoding"] = "identity"
        response = self.client.head(url, timeout=30)
        response.raise_for_status()
        self.length = int(response.headers["Content-Length"])
        self.pos = self.start = 0
        self.buffer = b""

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.length) + offset
        return self.pos

    def read(self, size=-1):
        if self.pos < 0:
            raise OSError("Negative range offset")
        size = min(self.length - self.pos, size if size >= 0 else self.length - self.pos)
        if size <= 0:
            return b""
        if self.pos < self.start or self.pos + size > self.start + len(self.buffer):
            endpoint = min(self.length, self.pos + max(size, 32 * 1024**2)) - 1
            expected = f"bytes {self.pos}-{endpoint}/{self.length}"
            for attempt in range(3):
                try:
                    with self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{endpoint}"},
                                         timeout=(20, 110), stream=True) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise OSError(f"Invalid HTTP range {response.status_code} {response.headers.get('Content-Range')}")
                        received = response.content
                    if len(received) != endpoint + 1 - self.pos:
                        raise OSError("Truncated HTTP range")
                    self.start, self.buffer = self.pos, received
                    break
                except (OSError, requests.RequestException):
                    if attempt == 2:
                        raise
        offset = self.pos - self.start
        self.pos += size
        return self.buffer[offset:offset + size]


def load_targets():
    labels = defaultdict(list)
    queries = defaultdict(set)
    for label_path in (PANEL / "labels.json", PANEL / "ciead" / "labels.json"):
        for row in json.loads(label_path.read_text(encoding="utf-8")):
            labels[row["key"]].append(row)
            queries[row["key"]].update(record["adduct"] for record in row["records"])
    formulas = defaultdict(set)
    for key, records in labels.items():
        for record in records:
            mol = Chem.MolFromSmiles(record["smiles"])
            formulas[heavy_formula(mol)].add(key)
    return labels, queries, formulas


def matcher(formulas):
    @lru_cache(maxsize=131072)
    def match(smiles):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol:
            possible = formulas.get(heavy_formula(mol))
            if possible:
                key = metric_key(smiles)
                if key in possible:
                    return key
        return None
    return match


def normalized_adduct(value):
    return {"[M+H]": "[M+H]+", "M+H": "[M+H]+", "[M-H]": "[M-H]-", "M-H": "[M-H]-"}.get(value, value)


def fraghub_rows(member, meta):
    with RangeFile(FRAGHUB) as handle, ZipFile(handle) as archive:
        info = archive.getinfo(member)
        meta.update(source_url=FRAGHUB, member=member, expected_crc32=f"{info.CRC:08x}", compressed_bytes=info.compress_size)
        with archive.open(info) as spectra:
            raw = io.TextIOWrapper(spectra, encoding="utf-8-sig", newline="")
            for row in csv.DictReader(raw, delimiter="\t"):
                yield dict(smiles=row["SMILES"], inchi=row["INCHI"], exact_mass=row["EXACTMASS"], spectrum_id=row["SPECTRUMID"],
                           study=row["FILENAME"], comment=row["COMMENT"], splash=row["SPLASH"],
                           predicted=row["PREDICTED"], ms_level=row["MSLEVEL"], adduct=row["PRECURSORTYPE"],
                           precursor=row["PRECURSORMZ"], ionization=row["IONIZATION"], peaks=row["PEAKS_LIST"],
                           source_name=row["NAME"], license=None)


def records_from_array(handle):
    decoder = json.JSONDecoder()
    buffer = ""
    index = 0
    at_start = True
    for chunk in iter(lambda: handle.read(2**20), ""):
        buffer = buffer[index:] + chunk
        index = 0
        while index < len(buffer):
            token = buffer[index]
            if token.isspace() or token == "," or (at_start and token == "["):
                index += 1
                at_start = False
                continue
            if token == "]":
                if buffer[index + 1:].strip() or handle.read(1).strip():
                    raise ValueError("Trailing data after MoNA JSON array")
                return
            try:
                item, end = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                break
            yield item
            index = end
    raise ValueError("Truncated MoNA JSON array")


def mona_rows(path, meta):
    with path.open("rb") as handle:
        meta["archive_sha256"] = file_digest(handle, "sha256").hexdigest()
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.endswith(".json")]
        with archive.open(member) as spectra:
            for item in records_from_array(io.TextIOWrapper(spectra, encoding="utf-8-sig")):
                if not item.get("compound"):
                    continue
                compound = item["compound"][0]
                properties = {x["name"].casefold(): str(x["value"]) for x in compound.get("metaData", [])}
                scan = {x["name"].casefold(): str(x["value"]) for x in item.get("metaData", []) if not x.get("computed")}
                tags = [entry.get("text", "") for entry in item.get("tags", [])]
                library = item.get("library") or {}
                author = item.get("submitter") or {}
                yield dict(smiles=properties.get("smiles"), inchi=compound.get("inchi") or properties.get("inchi"),
                           exact_mass=properties.get("total exact mass"),
                           spectrum_id=item["id"], study=library.get("library") or library.get("name") or path.stem,
                           comment=scan.get("comment"), splash=(item.get("splash") or {}).get("splash"),
                           predicted="true" if any("in silico" in text.casefold().replace("-", " ") for text in tags) else "false",
                           ms_level=scan.get("ms level"), adduct=scan.get("precursor type"),
                           precursor=scan.get("precursor m/z"), ionization=scan.get("ionization"),
                           peaks=item.get("spectrum"), source_name=[entry["name"] for entry in compound.get("names", []) if "name" in entry],
                           license=scan.get("license") or scan.get("licence"), author=scan.get("author") or author.get("lastName"),
                           publication=scan.get("publication"), tags=tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fraghub", choices=("NEG", "POS"))
    mode.add_argument("--mona", type=Path, nargs="+")
    args = parser.parse_args()
    csv.field_size_limit(16*1024**2)
    labels, query_adducts, formulas = load_targets()
    find_match = matcher(formulas)
    counts = Counter()
    source = defaultdict(dict)
    matches = []
    if args.fraghub:
        member = f"CSV/{args.fraghub}/{args.fraghub}_LC.csv"
        inputs = ((member, fraghub_rows(member, source[member])),)
    else:
        inputs = ((path.name, mona_rows(path, source[path.name])) for path in args.mona)
    for name, rows in inputs:
        for row in rows:
            counts["records"] += 1
            if counts["records"] % 100000 == 0:
                print(name, dict(counts), flush=True)
            if row["predicted"] != "false":
                counts["predicted_or_unknown"] += 1
                continue
            smiles = row.get("smiles")
            if not smiles and row.get("inchi", "") and row["inchi"].startswith("InChI="):
                molecule = Chem.MolFromInchi(row["inchi"])
                if molecule:
                    smiles = Chem.MolToSmiles(molecule)
            if not smiles:
                counts["no_structure"] += 1
                continue
            key = find_match(smiles)
            if key is None:
                continue
            ms_level = str(row.get("ms_level")).lower().replace(" ", "")
            adduct = normalized_adduct(row["adduct"])
            supported = adduct in query_adducts[key] and ms_level in {"2", "ms2", "ms/ms"}
            matches.append(dict(query_key=key, query_ids=[label["molecule_id"] for label in labels[key]],
                                source_input=name, compatible_query_adduct_and_ms2=supported, **row))
            counts["matched_records"] += 1
    report = dict(sources=source, targets=len(labels), counts=counts, matched_keys=len({r["query_key"] for r in matches}),
                  compatible_keys=len({r["query_key"] for r in matches if r["compatible_query_adduct_and_ms2"]}),
                  hits=matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "hits"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

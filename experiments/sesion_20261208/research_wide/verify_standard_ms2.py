"""Validate selected research-standard mzML members, without extracting the archive."""

import io
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import requests
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from coverage_trace import MASS_DELTAS, load_json
from standards_feasibility import FILES, authoritative_structures


ADDUCTS = {adduct: (1 if adduct.endswith("+") else -1, delta) for adduct, delta in MASS_DELTAS.items()}


class SelectiveRange(io.RawIOBase):
    """Access a public ZIP with small verified ranges so one member fits the read budget."""

    def __init__(self, url, length):
        self.url, self.length = url, length
        self.position, self.start, self.block = 0, 0, b""
        self.session = requests.Session()

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0 if whence == 0 else self.position if whence == 1 else self.length) + offset
        return self.position

    def read(self, size=-1):
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        size = min(size if size >= 0 else self.length, self.length - self.position)
        if size <= 0:
            return b""
        if not self.start <= self.position <= self.start + len(self.block) - size:
            end = min(self.length, self.position + max(size, 1024 * 1024)) - 1
            headers = {"Range": f"bytes={self.position}-{end}", "Accept-Encoding": "identity"}
            with self.session.get(self.url, headers=headers, timeout=(10, 24), stream=True) as response:
                expected = f"bytes {self.position}-{end}/{self.length}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Unexpected response to {headers['Range']}: {response.status_code}")
                self.block = response.content
                self.start = self.position
                if len(self.block) != end + 1 - self.start:
                    raise OSError("Truncated ZIP range")
        start = self.position - self.start
        self.position += size
        return self.block[start:start + size]

    def close(self):
        self.session.close()
        super().close()


def inspect_mzml(handle, mass):
    matches = {adduct: [] for adduct in ADDUCTS}
    total = 0
    for _, element in ElementTree.iterparse(handle, events=("end",)):
        if element.tag.rsplit("}", 1)[-1] != "spectrum":
            continue
        cv = {para.get("accession"): para.get("value") for para in element.iter()
              if para.tag.rsplit("}", 1)[-1] == "cvParam"}
        if cv.get("MS:1000511") == "2":
            total += 1
            value = cv.get("MS:1000744")
            if value:
                precursor = float(value)
                mode = 1 if "MS:1000130" in cv else -1 if "MS:1000129" in cv else None
                for adduct, (expected_mode, delta) in ADDUCTS.items():
                    expected = mass + delta
                    ppm = (precursor / expected - 1) * 1e6
                    if expected_mode == mode and abs(ppm) <= 10:
                        matches[adduct].append((ppm, int(element.get("defaultArrayLength", "0")),
                                                float(cv.get("MS:1000505") or 0)))
        element.clear()
    return {"ms2_total": total, "adducts": {
        adduct: {"matching_scans": len(found),
                 "scans_ge_3_peaks_bpi_ge_1000": sum(peaks >= 3 and intensity >= 1000 for _, peaks, intensity in found),
                 "median_ppm": np.median([e[0] for e in found]) if found else None}
        for adduct, found in matches.items()}}


def main():
    checks = load_json(FILES / "mfsa_feasibility.json")
    records = {row["sample_id"] for row in checks["rows"] if row.get("outside_catalogues_and_reference_indices")}
    catalogue, _ = authoritative_structures()
    output = []
    for index in FILES.glob("zip_index_15503081_*.json"):
        group = load_json(index)
        members = [r["name"] for r in group["members"] if r["name"].lower().endswith(".mzml")]
        selected = {qid: member for qid in records for member in members if Path(member).name.startswith(qid + "_")}
        if not selected:
            continue
        with SelectiveRange(group["source"]["links"]["self"], group["source"]["size"]) as remote, ZipFile(remote) as archive:
            for qid, member in sorted(selected.items()):
                mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(catalogue[qid]["smiles"]))
                print(f"Reading {qid}, {archive.getinfo(member).compress_size:,} compressed bytes", file=sys.stderr, flush=True)
                with archive.open(member) as handle:
                    result = inspect_mzml(handle, mass)
                result.update({"sample_id": qid, "archive_crc32": f"{archive.getinfo(member).CRC:08x}"})
                output.append(result)
                print(json.dumps(result), flush=True)
    if {record["sample_id"] for record in output} != records:
        raise ValueError("The selected original instrument files were not available for every eligible sample")
    (FILES / "mfsa_selected_ms2.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Export blinded CIeaD acquisitions for the independent cross-library control."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from trees import HERE, digest, metric_key

SRC = HERE.parent / "exp03" / "panel"


@lru_cache(maxsize=None)
def structure(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return metric_key(smiles), CalcMolFormula(molecule)


def main():
    queries, labels = [], defaultdict(list)
    source = SRC / "raw" / "ciead" / "cid.jsonl"
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key, formula = structure(row["smiles"])
            labels[key].append((row, formula))
    overlap = json.loads((SRC / "ciead" / "overlap_census.json").read_text(encoding="utf-8"))
    in_train = {row["key"] for row in overlap if row["in_train"]}
    private = []
    for key, entries in sorted(labels.items()):
        representative = min(entries, key=lambda entry: entry[0]["source_id"])
        # Opaque reproducible row identifier based on a source record, not a structure or name.
        identifier = "AQ_" + sha256(("CASMI-EXP04-CIEAD-v1|" + representative[0]["source_id"]).encode()).hexdigest()[:20]
        seen = set()
        source_ids = []
        for row, _ in sorted(entries, key=lambda entry: entry[0]["source_id"]):
            if row["adduct"] in seen:
                continue
            seen.add(row["adduct"])
            source_ids.append(row["source_id"])
            base_peak = max(row["intensity"])
            queries.append(dict(molecule_id=identifier, spectrum_id=f"{identifier}_S{len(seen):02}",
                                ionization_mode="positive" if row["adduct"] == "[M+H]+" else "negative",
                                adduct=row["adduct"], precursor_mz=row["precursor"], ms2_mzs=row["mz"],
                                ms2_normalized_intensities=[v / base_peak for v in row["intensity"]]))
        private.append(dict(molecule_id=identifier, key=key, formula=representative[1], source_ids=source_ids,
                            in_casmi_train=key in in_train))
    assert len({label["molecule_id"] for label in private}) == len(private)
    dest = HERE / "data" / "ciead_acquisition_blind.parquet"
    pq.write_table(pa.Table.from_pylist(queries), dest, compression="zstd")
    labels_path = HERE / "data" / "ciead_acquisition_labels.json"
    labels_path.write_text(json.dumps(private, indent=2) + "\n", encoding="utf-8")
    report = dict(molecules=len(private), spectra=len(queries), query_sha256=digest(dest),
                  input_sha256=digest(source), label_sha256=digest(labels_path))
    (HERE / "data" / "ciead_acquisition_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Census Exp03 queries against the MSnLib v8 detected-compound registry."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE / "external"))
from check_train_overlap import heavy_formula, metric_key

REGISTRY = WORKSPACE / "external" / "20250828_9libraries_only_detected_cleaned.parquet"
MD5 = "fe0fd40f75eebe8a09247a370da81c86"
PANELS = {
    "rypar": "labels.json",
    "reserve": "reserve_shortlist/labels.json",
    "ciead_novel": "ciead/labels.json",
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return file_digest(handle, algorithm).hexdigest()


def main():
    assert digest(REGISTRY, "md5") == MD5
    labels = {}
    panel = WORKSPACE / "exp03" / "panel"
    files = {name: panel / relative for name, relative in PANELS.items()}
    for name, path in files.items():
        rows = json.loads(path.read_text(encoding="utf-8"))
        labels[name] = {row["key"]: row["smiles"] for row in rows}
    path = panel / "raw" / "ciead" / "cid.jsonl"
    with path.open(encoding="utf-8") as handle:
        smiles = {json.loads(line)["smiles"] for line in handle}
    labels["ciead_acquisition"] = {metric_key(s): s for s in sorted(smiles)}
    files["ciead_acquisition"] = path

    targets = defaultdict(set)
    for key, smiles in list({**labels["ciead_acquisition"], **labels["rypar"], **labels["reserve"], **labels["ciead_novel"]}.items()):
        mol = Chem.MolFromSmiles(smiles)
        if key and mol:
            targets[heavy_formula(mol)].add(key)
    registry = pq.read_table(REGISTRY, columns=["library", "canonical_smiles", "polarity"]).to_pylist()
    by_key = defaultdict(set)
    invalid = 0
    for smiles, library, polarity in sorted({(row["canonical_smiles"] or "", row["library"], row["polarity"]) for row in registry}):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            invalid += 1
            continue
        possible = targets.get(heavy_formula(mol))
        if possible:
            key = metric_key(smiles)
            if key in possible:
                by_key[key].add((library, polarity))
    outputs = {}
    for name, cohort in labels.items():
        counts = Counter(library for key in cohort for library in {pair[0] for pair in by_key.get(key, [])})
        outputs[name] = dict(identities=len(cohort), found_in_detected_registry=sum(key in by_key for key in cohort),
                             by_library=dict(counts), found_in_nihnp_or_targetmol=sum(
                                 bool({library for library, _ in by_key.get(key, [])} & {"nihnp", "tmhtsnp"}) for key in cohort))
    report = dict(scope="Exact CASMI metric key in v8 detected registry. This records detections, not validated trees.",
                  registry_sha256=digest(REGISTRY), registry_rows=len(registry), unparsable_registry_triplets=invalid,
                  rdkit=rdBase.rdkitVersion, query_sha256={name: digest(path) for name, path in files.items()}, cohorts=outputs)
    (HERE / "registry_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

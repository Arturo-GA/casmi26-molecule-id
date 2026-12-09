"""Assess accession quality and structural independence of the Wageningen panel."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from rdkit import RDLogger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03/panel"))
from build import file_hash, reference_census, structure, train_census


def main():
    RDLogger.DisableLog("rdApp.warning")
    source = HERE / "pasl/spectra.json"
    data = json.loads(source.read_bytes())
    rows, formulas = defaultdict(list), defaultdict(set)
    excluded = Counter()
    for row in data:
        if row["Library_Class"] != "1" or row["Compound_Source"] == "Crude":
            excluded["without_gold_standard"] += 1
            continue
        smiles = row["Smiles"]
        raw, key, formula, _ = structure(smiles)
        if not key or raw[:14] != row["InChIKey_smiles"][:14] or raw[:14] != row["InChIKey_inchi"][:14]:
            excluded["conflicting_structure"] += 1
            continue
        record = {"smiles": smiles, "adduct": row["Adduct"], "accession": row["SpectrumID"]}
        rows[key].append(("pasl", record, None, raw[:14]))
        formulas[formula].add(key)
    train, train_info = train_census(formulas, rows)
    remainders = {f: keys - train for f, keys in formulas.items() if keys - train}
    library, files = reference_census(remainders) if remainders else ({}, {})
    past = set()
    for p in ("exp03/panel", "exp03/panel/ciead", "exp07/myco_panel", "exp29"):
        past.update(r["truth_metric_key"] for r in json.loads((ROOT / p / "labels.json").read_bytes()))
    free = set(rows) - train - set(library) - past
    output = dict(source_sha256=file_hash(source, "sha256"), spectra=len(data), excluded=dict(excluded),
                  gold_spectra=sum(map(len, rows.values())), identities=len(rows), train_exposed=len(train),
                  references_among_train_absent=len(library), previous_panels=len(set(rows) & past),
                  source_adducts=dict(Counter(r["Adduct"] for r in data)),
                  identity_clean=len(free), clean_adducts=dict(Counter(
                      r["adduct"] for k in free for _, r, _, _ in rows[k])),
                  clean={k: [r for _, r, _, _ in rows[k]] for k in sorted(free)},
                  train_census=train_info, reference_files=files)
    (HERE / "pasl/audit.json").write_text(json.dumps(output, indent=2), encoding="utf8")
    print({k: v for k, v in output.items() if k not in {"clean", "train_census", "reference_files"}}, flush=True)


if __name__ == "__main__":
    main()

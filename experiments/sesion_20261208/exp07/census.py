"""Screen structure metadata before downloading experimental spectra."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "exp03" / "panel"
sys.path.insert(0, str(PANEL))
from build import file_hash, reference_census, structure, train_census


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    rdBase.DisableLog("rdApp.warning")
    past = set()
    for path in (PANEL, PANEL / "ciead", PANEL / "reserve_shortlist"):
        past.update(structure(label["smiles"])[1] for label in
                    json.loads((path / "labels.json").read_text(encoding="utf-8")))

    formulas, scans, libraries = defaultdict(set), defaultdict(list), defaultdict(lambda: defaultdict(list))
    stats = {}
    for path in args.inputs:
        rows = json.loads(path.read_text(encoding="utf-8"))
        stats[path.stem] = Counter(rows=len(rows))
        for row in rows:
            smiles = row.get("smiles")
            raw, key, formula, _ = structure(smiles)
            if not key:
                stats[path.stem]["unresolved"] += 1
                continue
            if row.get("inchikey") and raw[:14] != row["inchikey"][:14]:
                stats[path.stem]["discordant_raw_key"] += 1
                continue
            record = {name: row.get(name) for name in ("compound_name", "smiles", "adduct", "spectrum_id")}
            formulas[formula].add(key)
            scans[key].append((path.stem, record, None, raw[:14]))
            libraries[path.stem][key].append(record)
    train, train_stats = train_census(formulas, scans)
    missing = {formula: keys - train - past for formula, keys in formulas.items() if keys - train - past}
    references, files = reference_census(missing) if missing else ({}, {})
    outputs, new = {}, set()
    for library, lookup in sorted(libraries.items()):
        keys = set(lookup)
        candidates = keys - train - past
        ref_keys = {key for key in candidates if references.get(key)}
        candidates -= ref_keys
        new.update(candidates)
        outputs[library] = dict(stats[library], canonical_keys=len(keys), train=len(keys & train),
                                previously_used=len(keys & past), exact_reference_absent_in_train=len(ref_keys),
                                candidate_keys=len(candidates),
                                candidates={key: lookup[key] for key in sorted(candidates)})
    unique = set(scans)
    result = dict(known_prior_keys=len(past), union=dict(canonical_keys=len(unique), train=len(unique & train),
                  previously_used=len(unique & past), candidate_keys=len(new)), train_census=train_stats,
                  reference_files=files, sources_sha256={path.name: file_hash(path, "sha256") for path in args.inputs},
                  libraries=outputs)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["union"], flush=True)
    for name, entry in outputs.items():
        print(name, {key: value for key, value in entry.items() if key != "candidates"}, flush=True)


if __name__ == "__main__":
    main()

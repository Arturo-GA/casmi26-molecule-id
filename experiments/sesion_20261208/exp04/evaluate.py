"""Audit exact measured-tree coverage or score already-frozen blinded lists."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from compare import Bank
from trees import digest

ARMS = ("ms2", "flat", "tree", "permuted")


def label_map(path):
    result = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        if not row.get("formula"):
            row["formula"] = CalcMolFormula(Chem.MolFromSmiles(row["smiles"]))
        result[row["molecule_id"]] = row
    return result


def exact_coverage(bank, query, labels, omit):
    coverage = defaultdict(dict)
    for scan in pq.read_table(query, columns=["molecule_id", "adduct", "precursor_mz"]).to_pylist():
        identifier = scan["molecule_id"]
        if identifier in omit:
            continue
        for _, _, tree in bank.window(scan["adduct"], scan["precursor_mz"]):
            coverage[identifier][tree["key"]] = tree["formula"]
    bank_keys = {tree["key"] for entries in bank.entries.values() for _, _, tree in entries}
    usable = {key: row for key, row in labels.items() if key not in omit}
    return dict(identities=len(usable), bank_exact=sum(row["key"] in bank_keys for row in usable.values()),
                exact_in_mass_adduct_window=sum(row["key"] in coverage.get(i, {}) for i, row in usable.items()),
                exact_with_same_formula_alternative=sum(row["key"] in coverage.get(i, {}) and any(
                    key != row["key"] and formula == row["formula"] for key, formula in coverage[i].items())
                                                       for i, row in usable.items()),
                queries_with_any_candidate=len(coverage))


def score_predictions(path, labels):
    audit = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            prediction = json.loads(line)
            identifier = prediction["molecule_id"]
            label = labels[identifier]
            candidates = prediction["candidates"]
            truth = label["key"]
            members = {candidate["key"]: candidate["views"] for candidate in candidates}
            same_formula = {candidate["key"] for candidate in candidates if any(
                view["formula"] == label["formula"] for view in candidate["views"])}
            true_views = members.get(truth, [])
            row = dict(molecule_id=identifier, truth=truth, exact_covered=bool(true_views),
                       candidate_count=len(members), same_formula_choices=len(same_formula),
                       isomer_challenge=truth in same_formula and len(same_formula) >= 2,
                       train_exposed=label.get("in_casmi_train"),
                       true_max_branches=max((view["branches"] for view in true_views), default=0))
            for arm in ARMS:
                scores = {key: max(view[arm] for view in views) for key, views in members.items()}
                ranked = sorted(scores, key=lambda key: (-scores[key], key))
                row[f"{arm}_rank"] = ranked.index(truth) + 1 if truth in scores else None
                restricted = [key for key in ranked if key in same_formula]
                row[f"{arm}_isomer_rank"] = restricted.index(truth) + 1 if truth in same_formula else None
            audit.append(row)
    assert {row["molecule_id"] for row in audit} == labels.keys()
    return audit


def summary(rows, suffix):
    def metrics(ranks):
        n = len(ranks)
        return dict(top1=sum(rank == 1 for rank in ranks), top25=sum(rank is not None and rank <= 25 for rank in ranks),
                    mrr25=sum(1/rank for rank in ranks if rank is not None and rank <= 25)/n if n else None)
    return dict(identities=len(rows), **{arm: metrics([row[f"{arm}_{suffix}"] for row in rows]) for arm in ARMS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--omit", nargs="*", default=[])
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    labels = label_map(args.labels)
    if args.predictions:
        frozen = json.loads(args.predictions.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        assert frozen["query_sha256"] == digest(args.query)
        assert frozen["predictions_sha256"] == digest(args.predictions)
        audit = score_predictions(args.predictions, labels)
        audit = [row for row in audit if row["molecule_id"] not in args.omit]
        with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=audit[0].keys())
            writer.writeheader()
            writer.writerows(audit)
        covered = [row for row in audit if row["exact_covered"]]
        isomers = [row for row in covered if row["isomer_challenge"]]
        report = dict(exact_covered=len(covered), all=summary(audit, "rank"), covered=summary(covered, "rank"),
                      same_formula_subset_full_pool=summary(isomers, "rank"),
                      same_formula_subset_restricted=summary(isomers, "isomer_rank"),
                      isomers_with_multibranch_exact=sum(row["true_max_branches"] >= 2 for row in isomers),
                      train_exposed_exact=sum(bool(row["train_exposed"]) for row in covered),
                      train_exposed_isomers=sum(bool(row["train_exposed"]) for row in isomers),
                      frozen_sha256=frozen["predictions_sha256"])
    elif args.trees:
        report = exact_coverage(Bank(args.trees), args.query, labels, args.omit)
        report.update(query_sha256=digest(args.query), trees_sha256=digest(args.trees))
    else:
        raise ValueError("Supply --trees for coverage or --predictions for evaluation")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

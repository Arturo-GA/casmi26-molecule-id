"""Score frozen botanical evidence against the official CASMI identity metric."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_labels(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    indexed = {row["molecule_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicated molecule_id in labels")
    return indexed


def standalone(shortlist, labels, occurrences, metric):
    labels = load_labels(labels)
    lines = [json.loads(line) for line in shortlist.read_text(encoding="utf-8").splitlines()]
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    results = []
    for row in lines:
        label = labels[row["molecule_id"]]
        truth = label["truth_metric_key"]
        options = {metric(candidate["smiles"]): candidate["smiles"] for candidate in row["candidates"]}
        if None in options:
            raise ValueError("Unreadable LOTUS candidate")
        genus_table = pq.read_table(occurrences, columns=["smiles", "organism_name", "reference_doi"],
                                    filters=[("genus", "=", row["genus"])]).to_pylist()
        exact_occs = []
        closest = None
        q_fp = fingerprint.GetFingerprint(Chem.MolFromSmiles(label["smiles"]))
        for occurrence in genus_table:
            smiles = occurrence["smiles"]
            if not smiles:
                continue
            if metric(smiles) == truth:
                exact_occs.append({k: occurrence[k] for k in ("organism_name", "reference_doi")})
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            similarity = DataStructs.TanimotoSimilarity(q_fp, fingerprint.GetFingerprint(mol))
            if closest is None or similarity > closest["tanimoto"]:
                closest = dict(tanimoto=similarity, smiles=smiles, organism=occurrence["organism_name"])
        recorded_truth = pq.read_table(occurrences, columns=["genus", "organism_name", "reference_doi"],
                                       filters=[("raw_key", "=", label["query_raw_key"])]).to_pylist()
        results.append(dict(molecule_id=row["molecule_id"], arm=row["arm"], inferred_genus=row["genus"],
                            truth_metric_key=truth, target_name=label["name"], official_candidate_keys=sorted(options),
                            exact_window_hit=truth in options, tied_positions=[1, len(options)] if truth in options else None,
                            exact_occurrence_in_inferred_genus=exact_occs,
                            truth_documented_genera=sorted({r["genus"] for r in recorded_truth}),
                            closest_structure_in_inferred_genus=closest))
    return dict(queries=len(labels), anchored_windows=len(results),
                exact_window_hits=sum(row["exact_window_hit"] for row in results), per_query=results)


def read_rankings(path, metric):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {row["molecule_id"]: [metric(s) for s in row["smiles"].split(";") if s] for row in rows}
    if len(data) != len(rows) or any(len(ranking) > 25 for ranking in data.values()):
        raise ValueError(f"Invalid ranking export {path}")
    return data


def rank_eval(labels_path, base_path, out_dir, metric, anchors=None):
    labels = load_labels(labels_path)
    original = read_rankings(base_path, metric)
    if labels.keys() != original.keys():
        raise ValueError("Baseline IDs differ from labels")
    anchored = {}
    if anchors:
        for line in anchors.read_text(encoding="utf-8").splitlines():
            anchor = json.loads(line)
            mid = anchor["molecule_id"]
            if mid in labels and anchor["arm"] == "anchored":
                anchored[mid] = anchor["genus"]
    report = {}
    for path in sorted(out_dir.glob("*.csv")):
        candidates = read_rankings(path, metric)
        if candidates.keys() != original.keys():
            raise ValueError(f"Ranking IDs differ from baseline in {path}")
        rescues, losses, changed = [], [], []
        promotions, deteriorations, anchored_cases = [], [], []
        base_rr = rr = 0.
        for mid, label in labels.items():
            target = label["truth_metric_key"]
            before, after = original[mid], candidates[mid]
            old = before.index(target) + 1 if target in before else 0
            new = after.index(target) + 1 if target in after else 0
            base_rr += 1 / old if old else 0
            rr += 1 / new if new else 0
            if not old and new:
                rescues.append(mid)
            if old and not new:
                losses.append(mid)
            effect = dict(molecule_id=mid, old_rank=old, new_rank=new, name=label["name"])
            if new and (not old or new < old):
                promotions.append(effect)
            if old and (not new or old < new):
                deteriorations.append(effect)
            if mid in anchored:
                anchored_cases.append(dict(effect, inferred_genus=anchored[mid],
                                           truth_in_baseline_top10=0 < old <= 10))
            if before != after:
                changed.append(effect)
        report[path.stem] = dict(changed=changed, rescued=rescues, lost=losses,
                                promotions=promotions, deteriorations=deteriorations,
                                anchored_cases=anchored_cases,
                                baseline_mrr=base_rr/len(labels), final_mrr=rr/len(labels),
                                delta_mrr=(rr-base_rr)/len(labels))
    return dict(queries=len(labels), baseline_sha256=digest(base_path), policies=report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--metric-tools", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    subs = p.add_subparsers(dest="command", required=True)
    unconditioned = subs.add_parser("standalone")
    unconditioned.add_argument("--shortlist", required=True, type=Path)
    unconditioned.add_argument("--expected-sha256", required=True)
    unconditioned.add_argument("--occurrences", required=True, type=Path)
    ranked = subs.add_parser("ranked")
    ranked.add_argument("--baseline", required=True, type=Path)
    ranked.add_argument("--predictions", required=True, type=Path)
    ranked.add_argument("--anchors", type=Path)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    sys.path.insert(0, str(args.metric_tools))
    from metric_key import metric_key
    metric = lru_cache(maxsize=50_000)(metric_key)
    if args.command == "standalone":
        frozen_sha = digest(args.shortlist)
        if frozen_sha != args.expected_sha256:
            raise ValueError("Candidate shortlist checksum differs from the frozen value")
        result = standalone(args.shortlist, args.labels, args.occurrences, metric)
        result["shortlist_sha256"] = frozen_sha
    else:
        result = rank_eval(args.labels, args.baseline, args.predictions, metric, args.anchors)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Bound decision gains and losses on frozen, labelled historical shortlists."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "r10_confirmation": "historical_r10_outputs/r10_midx0479_shortlist.csv",
    "r61_masked": "historical_r61_outputs/r61_0480_masked_shortlist.csv",
    "r78_v589": "r78_v589/shortlist_join.csv",
}


@lru_cache(None)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def eligible_rows(name, path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if name != "r10_confirmation" or row["historical_split"] == "confirmation":
                yield row


def read_lists(name, path, metric_key):
    groups = defaultdict(list)
    for row in eligible_rows(name, path):
        rank = int(row["rank"])
        smiles = row["smiles"]
        candidate = row.get("candidate_metric_key") or metric_key(smiles)
        truth = row.get("truth_metric_key") or row["query_metric_key"]
        groups[row["query_id"]].append((rank, smiles, candidate == truth))
    return [sorted(candidates) for candidates in groups.values()]


def read_rypar_replay(metric_key):
    folder = ROOT / "exp03/base531/results"
    receipt = json.loads((folder / "execution_receipt.json").read_text(encoding="utf-8"))
    if not receipt["is_full_run"] or receipt["processed_molecules"] != 43:
        raise ValueError("Rypar replay did not complete all 43 queries")
    labels = json.loads((ROOT / "exp03/panel/labels.json").read_text(encoding="utf-8"))
    truth = {row["molecule_id"]: row["truth_metric_key"] for row in labels}
    with (folder / "replay_ranked.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 43 or {row["molecule_id"] for row in rows} != set(truth):
        raise ValueError("Rypar replay and labelled evaluation cohort differ")
    return [[(rank, smiles, metric_key(smiles) == truth[row["molecule_id"]])
             for rank, smiles in enumerate(filter(None, row["smiles"].split(";")), 1)] for row in rows]


def summarize(groups):
    truth_ranks = [next((rank for rank, _, is_truth in rows if is_truth), 0) for rows in groups]
    same_groups = [rows for rows in groups if len(rows) >= 2 and formula(rows[0][1]) is not None
                   and formula(rows[0][1]) == formula(rows[1][1])]
    all_top1 = sum(rank == 1 for rank in truth_ranks)
    all_top2 = sum(rank == 2 for rank in truth_ranks)
    same_top1 = sum(rows[0][2] for rows in same_groups)
    same_top2 = sum(rows[1][2] for rows in same_groups)
    return {
        "n": len(groups), "top1": all_top1, "top2_only": all_top2,
        "top25": sum(rank > 0 for rank in truth_ranks),
        "mrr25": np.mean([1 / rank if rank else 0 for rank in truth_ranks]),
        "same_formula_top1_top2": len(same_groups),
        "same_formula_leader_correct": same_top1,
        "same_formula_challenger_correct": same_top2,
        "same_formula_both_wrong": len(same_groups) - same_top1 - same_top2,
        "same_formula_oracle_swap_delta_max": same_top2 / (2 * len(groups)),
        "unconditional_same_formula_swap_delta": (same_top2 - same_top1) / (2 * len(groups)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-repo", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key

    RDLogger.DisableLog("rdApp.*")
    key = lru_cache(None)(metric_key)
    output = {name: summarize(read_lists(name, ROOT / "baseline" / path, key))
              for name, path in INPUTS.items()}
    if (ROOT / "exp03/base531/results/replay_ranked.csv").exists():
        output["rypar_replay_0531"] = summarize(read_rypar_replay(key))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

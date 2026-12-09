"""Measure exact structural reach after both sets of blind predictions are frozen."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

from inventory import original_inventory
from run import HERE, read_inventory, sha256
from diagnose_coverage import inverse, key
from spectra import OFFSETS


def measure(labels, by_method, train):
    decompositions = []
    for row in labels.to_dict(orient="records"):
        query_smiles = row.get("truth_smiles") or row.get("smiles")
        if not query_smiles:
            raise ValueError(f"Missing a structure for {row['molecule_id']}")
        for method, blocks in by_method.items():
            inventory = {(b.family, b.key): b for b in blocks if not b.name.endswith("-control")}
            for family, bkey, akey, araw, formula in sorted(inverse(query_smiles, inventory)):
                decompositions.append(dict(molecule_id=row["molecule_id"], method=method, family=family,
                                           component_b=bkey, parent_metric=akey,
                                           parent_raw=araw, parent_formula=formula))
    fields = ["molecule_id", "method", "family", "component_b", "parent_metric", "parent_raw", "parent_formula"]
    frame = pd.DataFrame(decompositions, columns=fields)
    parent_polarities, block_polarities = defaultdict(set), defaultdict(set)
    if len(frame):
        parent_keys = set(frame.parent_metric)
        block_keys = set(frame.component_b)
        train_data = pq.read_table(train, columns=["inchikey14", "normalized_smiles", "adduct", "num_peaks"],
                                   filters=[[("molecular_formula", "in", sorted(set(frame.parent_formula)))],
                                            [("inchikey14", "in", sorted(block_keys))]])
        rows = train_data.to_pandas().drop_duplicates(["inchikey14", "normalized_smiles", "adduct", "num_peaks"])
        for row in rows.itertuples(index=False):
            if row.adduct not in OFFSETS or not row.normalized_smiles or not row.num_peaks >= 3:
                continue
            polarity = row.adduct[-1]
            if row.inchikey14 in block_keys:
                block_polarities[row.inchikey14].add(polarity)
            official = key(row.normalized_smiles)
            if official in parent_keys:
                parent_polarities[official].add(polarity)
    frame["parent_polarities"] = ["".join(sorted(parent_polarities[x])) for x in frame.parent_metric]
    frame["block_polarities"] = ["".join(sorted(block_polarities[x])) for x in frame.component_b]
    frame["common_polarities"] = ["".join(sorted(set(a) & set(b)))
                                  for a, b in zip(frame.parent_polarities, frame.block_polarities)]
    report = {}
    for method in by_method:
        rows = frame[frame.method.eq(method)]
        report[method] = dict(queries=labels.molecule_id.nunique(), decompositions=len(rows),
                              structure_possible=rows.molecule_id.nunique(),
                              with_measured_parent=rows.loc[rows.parent_polarities.ne(""), "molecule_id"].nunique(),
                              with_both_measured_same_polarity=rows.loc[rows.common_polarities.ne(""),
                                                                        "molecule_id"].nunique())
    return frame, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--inventory", type=Path, default=HERE / "inventory.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    train_hash = sha256(args.train)
    tools = args.train.parent.parent / "tools"
    inventories = dict(original=original_inventory(), extended=read_inventory(args.inventory, train_hash, tools))
    labels = (pd.DataFrame(json.loads(args.labels.read_text(encoding="utf-8")))
              if args.labels.suffix == ".json" else pd.read_csv(args.labels, keep_default_na=False))
    frame, report = measure(labels, inventories, args.train)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "decompositions.csv", index=False)
    (args.out / "structure_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

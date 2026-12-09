"""Apply a frozen PF1600 genus prior to a blind baseline list."""

import argparse
from collections import Counter, defaultdict
import hashlib
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from occurrences import direct_window, neutral_masses


ARMS = ("genus", "shuffled", "anchored", "anchored_shuffled")


@lru_cache(maxsize=50_000)
def raw_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def catalogue_candidates(library, targets, evidence, by_genus, official_key):
    result = defaultdict(dict)
    if not evidence:
        return result
    for mode in ("lotus_pos", "lotus_neg"):
        root = library / mode
        masses = np.load(root / "mass.npy", mmap_mode="r")
        structures = pq.read_table(root / "identities.parquet", columns=["smiles"])["smiles"].to_pylist()
        if len(masses) != len(structures):
            raise ValueError("Unaligned LOTUS mass and structure files")
        order = np.argsort(masses)
        sorted_masses = masses[order]
        for key, genera in evidence.items():
            for mass in targets[key]:
                lo = sorted_masses.searchsorted(mass * (1 - 1e-5))
                hi = sorted_masses.searchsorted(mass * (1 + 1e-5), side="right")
                for i in order[lo:hi]:
                    smiles = structures[i]
                    raw = raw_key(smiles)
                    matched = [genus for genus in genera if raw in by_genus[genus]]
                    if matched:
                        mol = Chem.MolFromSmiles(smiles)
                        if abs(Descriptors.ExactMolWt(mol) - mass) > mass * 1e-5:
                            continue
                        identity = official_key(smiles)
                        if identity:
                            for genus in matched:
                                previous = result[key, genus].get(identity)
                                if previous is None or smiles < previous:
                                    result[key, genus][identity] = smiles
    return result


def apply(baseline, genus, candidates, by_genus, official_key):
    if not genus:
        return baseline, baseline, 0
    known = {official_key(smiles) for smiles in baseline}
    external = sorted(set(candidates).difference(known))
    tail = baseline[:25 - len(external)] + [candidates[i] for i in external] if 1 <= len(external) <= 3 else baseline
    present = {official_key(s): i for i, s in reversed(list(enumerate(baseline[:10])))
               if raw_key(s) in by_genus[genus]}
    reordered = baseline
    if len(present) == 1:
        index = next(iter(present.values()))
        if index >= 5:
            reordered = baseline[:4] + baseline[index:index + 1] + baseline[4:index] + baseline[index + 1:]
    return tail, reordered, len(external)


def run(panel, queries, diagnostics, occurrence_path, lotus_structures, baseline_path, metric_tools, out):
    sys.path.insert(0, str(metric_tools))
    from metric_key import metric_key
    official_key = lru_cache(maxsize=50_000)(metric_key)
    baseline = pd.read_csv(baseline_path, dtype=str, keep_default_na=False)
    diagnostics = [json.loads(line) for line in diagnostics.read_text(encoding="utf-8").splitlines()]
    rows = {r["molecule_id"]: r for r in diagnostics if r["panel"] == panel}
    if baseline.molecule_id.duplicated().any() or set(rows) != set(baseline.molecule_id):
        raise ValueError("Baseline and PF1600 diagnostics must cover the same panel")
    targets = neutral_masses({panel: queries})
    signal = {(panel, mid): {row[arm]["genus"] for arm in ARMS if row[arm]["genus"]} for mid, row in rows.items()}
    signal = {mid: genera for mid, genera in signal.items() if genera}
    genera = sorted({genus for values in signal.values() for genus in values})
    by_genus = defaultdict(set)
    if genera:
        table = pq.read_table(occurrence_path, columns=["genus", "raw_key"],
                              filters=[("genus", "in", genera)])
        for row in table.to_pylist():
            by_genus[row["genus"]].add(row["raw_key"])
    if {"mass", "smiles"}.issubset(pq.ParquetFile(occurrence_path).schema_arrow.names):
        matched = defaultdict(dict)
        for mid, wanted in signal.items():
            for candidate in direct_window(occurrence_path, wanted, targets[mid]):
                smiles = candidate["smiles"]
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or all(abs(Descriptors.ExactMolWt(mol) - mass) > mass * 1e-5
                                      for mass in targets[mid]):
                    continue
                identity = official_key(smiles)
                if identity:
                    group = matched[mid, candidate["genus"]]
                    if identity not in group or smiles < group[identity]:
                        group[identity] = smiles
    else:
        matched = catalogue_candidates(lotus_structures, targets, signal, by_genus, official_key)
    counts = {arm: Counter() for arm in ARMS}
    results = {arm: {"tail": [], "rerank": []} for arm in ARMS}
    for record in baseline.itertuples(index=False):
        mid = record.molecule_id
        before = record.smiles.split(";") if record.smiles else []
        if len(before) > 25:
            raise ValueError(f"Baseline exceeds 25 candidates for {mid}")
        for arm in ARMS:
            genus = rows[mid][arm]["genus"]
            tail, ranked, novel = apply(before, genus, matched[(panel, mid), genus], by_genus, official_key)
            counts[arm].update({"genus": bool(genus), "any_novel": novel > 0,
                                "tail_changed": tail != before, "rerank_changed": ranked != before})
            results[arm]["tail"].append((mid, ";".join(tail)))
            results[arm]["rerank"].append((mid, ";".join(ranked)))
    out.mkdir(exist_ok=True, parents=True)
    output_hashes = {}
    for arm, policies in results.items():
        for policy, rows in policies.items():
            destination = out / f"{arm}_{policy}.csv"
            changed = "tail_changed" if policy == "tail" else "rerank_changed"
            if counts[arm][changed]:
                pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(destination, index=False)
            else:
                copyfile(baseline_path, destination)
            output_hashes[destination.name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report = dict(panel=panel, queries=len(baseline), counts=counts, output_hashes=output_hashes)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.warning")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True)
    for arg in ("queries", "diagnostics", "occurrences", "lotus-structures", "baseline", "metric-tools", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.queries, args.diagnostics, args.occurrences, args.lotus_structures,
        args.baseline, args.metric_tools, args.out)

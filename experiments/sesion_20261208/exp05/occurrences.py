"""Materialize cited LOTUS occurrences and estimate pre-baseline candidate coverage."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


LOTUS_MD5 = "cf0cf2afa2ca4d758b68f2e39d466f5d"
LOTUS_FULL_MD5 = "b17048b3b77daae9ab1e480b6591aabd"
PROTON = 1.00727646662
ADDUCT_OFFSETS = {"[M+H]+": PROTON, "[M-H]-": -PROTON}


def build(source, out):
    with source.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != LOTUS_MD5:
            raise ValueError("LOTUS downloaded bytes differ from the Zenodo record")
    df = pd.read_csv(source, compression="gzip", dtype=str, keep_default_na=False,
                     usecols=["structure_inchikey", "organism_name", "organism_wikidata",
                              "reference_doi", "reference_wikidata"])
    subset = df[df.structure_inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
                & (df.reference_doi.ne("") | df.reference_wikidata.ne(""))].copy()
    subset["genus"] = subset.organism_name.str.extract(r"^([A-Z][a-z-]+)(?:\s|$)", expand=False)
    subset = subset.dropna(subset=["genus"])
    subset["raw_key"] = subset.structure_inchikey.str[:14]
    subset = subset.sort_values(["genus", "raw_key", "structure_inchikey", "organism_name", "reference_doi"])
    subset = subset.drop_duplicates()
    subset.to_parquet(out, index=False)
    stats = dict(zenodo_record=19360665, input_rows=len(df), retained_rows=len(subset),
                 connectivity_keys=subset.raw_key.nunique(), genus_strings=subset.genus.nunique(),
                 genus_connectivity_pairs=len(subset[["genus", "raw_key"]].drop_duplicates()))
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def build_full(source, out):
    with source.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != LOTUS_FULL_MD5:
            raise ValueError("LOTUS structures differ from the Zenodo record")
    fields = {
        "structure_inchikey": "structure_inchikey",
        "structure_smiles": "smiles",
        "structure_exact_mass": "mass",
        "organism_taxonomy_08genus": "genus",
        "organism_name": "organism_name",
        "reference_doi": "reference_doi",
        "reference_wikidata": "reference_wikidata",
    }
    df = pd.read_csv(source, compression="gzip", dtype=str, keep_default_na=False,
                     usecols=list(fields)).rename(columns=fields)
    df["mass"] = pd.to_numeric(df.mass, errors="coerce")
    selected = df[df.structure_inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
                  & (df.reference_doi.ne("") | df.reference_wikidata.ne(""))
                  & df.genus.str.fullmatch(r"[A-Z][a-z-]+")].copy()
    selected["raw_key"] = selected.structure_inchikey.str[:14]
    selected = selected.sort_values(["genus", "mass", "raw_key"]).drop_duplicates()
    selected.to_parquet(out, index=False)
    structural = selected.loc[selected.mass.gt(0) & selected.smiles.ne("")]
    summary = dict(zenodo_record=19360665, input_rows=len(df), retained_rows=len(selected),
                   raw_keys=selected.raw_key.nunique(), rows_with_structure_and_mass=len(structural),
                   genera=selected.genus.nunique())
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def direct_window(occurrences, genera, masses):
    fields = ["genus", "raw_key", "mass", "smiles"]
    filters = [[("genus", "=", genus), ("mass", ">=", mass * (1 - 11e-6)),
                ("mass", "<=", mass * (1 + 11e-6))]
               for genus in sorted(genera) for mass in sorted(masses)]
    if not filters:
        return []
    rows = pq.read_table(occurrences, columns=fields, filters=filters).to_pylist()
    valid = {}
    for row in rows:
        if row["smiles"] and any(abs(row["mass"] - m) <= m * 11e-6 for m in masses):
            valid[row["genus"], row["smiles"]] = row
    return valid.values()


def neutral_masses(panels):
    targets = defaultdict(set)
    for name, path in panels.items():
        for row in pq.read_table(path, columns=["molecule_id", "precursor_mz", "adduct"]).to_pylist():
            adduct = row["adduct"]
            if adduct in ADDUCT_OFFSETS and row["precursor_mz"]:
                targets[name, row["molecule_id"]].add(row["precursor_mz"] - ADDUCT_OFFSETS[adduct])
    return targets


def bound(occurrences, diagnostics, panels, library, out, shortlist=None):
    targets = neutral_masses(panels)
    with diagnostics.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    controls = ("genus", "shuffled", "anchored", "anchored_shuffled")
    genera = sorted({r[arm]["genus"] for r in rows for arm in controls if r[arm]["genus"]})
    by_genus = defaultdict(set)
    has_structures = {"mass", "smiles"}.issubset(pq.ParquetFile(occurrences).schema_arrow.names)
    if genera and not has_structures:
        df = pq.read_table(occurrences, columns=["genus", "raw_key"],
                           filters=[("genus", "in", genera)]).to_pylist()
        for entry in df:
            by_genus[entry["genus"]].add(entry["raw_key"])
    paths = (library / "lotus_pos", library / "lotus_neg")
    candidates = defaultdict(set)
    windows = defaultdict(dict)
    if has_structures:
        for row in rows:
            mid = (row["panel"], row["molecule_id"])
            wanted = {row[arm]["genus"] for arm in controls if row[arm]["genus"]}
            for candidate in direct_window(occurrences, wanted, targets[mid]):
                mol = Chem.MolFromSmiles(candidate["smiles"])
                if mol is not None and any(abs(Descriptors.ExactMolWt(mol) - mass) <= mass * 1e-5
                                           for mass in targets[mid]):
                    candidates[mid, candidate["genus"]].add(candidate["raw_key"])
                    windows[mid, candidate["genus"]][candidate["smiles"]] = candidate
    elif genera:
        for root in paths:
            masses = np.load(root / "mass.npy", mmap_mode="r")
            smiles = pq.read_table(root / "identities.parquet", columns=["smiles"])["smiles"].to_pylist()
            if len(masses) != len(smiles):
                raise ValueError("The LOTUS mass/SMILES arrays differ in length")
            order = np.argsort(masses)
            sorted_masses = masses[order]
            for row in rows:
                mid = (row["panel"], row["molecule_id"])
                wanted = [row[arm]["genus"] for arm in controls if row[arm]["genus"]]
                for mass in targets[mid] if wanted else ():
                    lo, hi = np.searchsorted(sorted_masses, [mass * (1 - 1e-5), mass * (1 + 1e-5)])
                    for idx in order[lo:hi]:
                        mol = Chem.MolFromSmiles(smiles[idx])
                        if mol is None:
                            continue
                        raw_key = Chem.MolToInchiKey(mol)[:14]
                        for genus in wanted:
                            if raw_key in by_genus[genus]:
                                candidates[mid, genus].add(raw_key)
    summary = {}
    for row in rows:
        panel = summary.setdefault(row["panel"], {arm: dict(genus=0, any_lotus_window=0) for arm in controls})
        for arm in controls:
            genus = row[arm]["genus"]
            panel[arm]["genus"] += bool(genus)
            panel[arm]["any_lotus_window"] += bool(candidates[(row["panel"], row["molecule_id"]), genus])
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if shortlist is not None:
        if not has_structures:
            raise ValueError("Shortlist export requires the frozen LOTUS structures")
        with shortlist.open("w", encoding="utf-8") as handle:
            for row in rows:
                mid = (row["panel"], row["molecule_id"])
                for arm in controls:
                    genus = row[arm]["genus"]
                    if genus:
                        structures = sorted(windows[mid, genus].values(),
                                            key=lambda record: (record["raw_key"], record["smiles"]))
                        handle.write(json.dumps(dict(panel=mid[0], molecule_id=mid[1], arm=arm,
                                                     genus=genus, candidates=structures)) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.warning")
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for mode in ("build", "build-full"):
        b = cmds.add_parser(mode)
        b.add_argument("--source", required=True, type=Path)
        b.add_argument("--out", required=True, type=Path)
    s = cmds.add_parser("bound")
    s.add_argument("--occurrences", required=True, type=Path)
    s.add_argument("--diagnostics", required=True, type=Path)
    s.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    s.add_argument("--library", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--shortlist", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.source, args.out)
    elif args.command == "build-full":
        build_full(args.source, args.out)
    else:
        panels = {name: Path(path) for name, path in (item.split("=", 1) for item in args.queries)}
        bound(args.occurrences, args.diagnostics, panels, args.library, args.out, args.shortlist)

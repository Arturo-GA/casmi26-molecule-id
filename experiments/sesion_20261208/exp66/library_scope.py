"""Retrospective structural ceiling. The labels never choose a competition candidate."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03"))
from evaluate_rescues import key, REPO


def read(path):
    return json.loads(path.read_bytes())


def targets():
    ranks = pd.read_csv(ROOT / "exp64/paired.csv").set_index("mid")["actual_frnet_ice_tail_rank"].to_dict()
    mfsa = read(ROOT / "exp62/native_mfsa/blind_pubchem/evaluation.json")
    ranks.update({r["mid"]: r["base"] or 0 for r in mfsa["rows"]["all_pubchem_and_main_pool"]})
    out = []
    for panel, path in {"rypar": "exp03/panel", "ciead": "exp03/panel/ciead",
                        "myco": "exp07/myco_panel", "mfsa": "exp29"}.items():
        for r in read(ROOT / path / "labels.json"):
            mid = r["molecule_id"]
            out.append(dict(panel=panel, mid=mid, truth=r["truth_metric_key"],
                            raw=r["query_raw_key"][:14], rank=int(ranks[mid]), name=r["name"],
                            formula=CalcMolFormula(Chem.MolFromSmiles(r["smiles"]))))
    return out


def spectraverse(path):
    fields = ["SOURCE", "TITLE", "FORMULA", "SMILES", "INCHIKEY", "MS_LEVEL", "ADDUCT", "INSTRUMENT_TYPE"]
    columns = dict(SOURCE="source", TITLE="id", FORMULA="formula", SMILES="smiles",
                   INCHIKEY="raw", ADDUCT="adduct", INSTRUMENT_TYPE="instrument")
    for frame in pd.read_csv(path, usecols=fields, dtype=str, keep_default_na=False, chunksize=50000):
        frame = frame[frame.MS_LEVEL.isin(["2", "2.0", "MS2"])]
        yield from frame.rename(columns=columns)[list(columns.values())].to_dict(orient="records")


MB_FIELDS = re.compile(rb"^(ACCESSION: |CH\$FORMULA: |CH\$SMILES: |CH\$IUPAC: |CH\$LINK: INCHIKEY |AC\$MASS_SPECTROMETRY: MS_TYPE |MS\$FOCUSED_ION: PRECURSOR_TYPE |AC\$INSTRUMENT_TYPE: |DATE: |SP\$SCIENTIFIC_NAME: |CH\$COMPOUND_CLASS: |LICENSE: )([^\r\n]+)", re.MULTILINE)


def massbank(path):
    with ZipFile(path) as z:
        for entry in z.infolist():
            if not entry.filename.endswith(".txt") or entry.is_dir():
                continue
            d = {field: value.decode("utf-8", errors="replace").strip()
                 for field, value in MB_FIELDS.findall(z.read(entry))}
            if d.get(b"AC$MASS_SPECTROMETRY: MS_TYPE ") != "MS2":
                continue
            yield dict(id=d.get(b"ACCESSION: ", ""), formula=d.get(b"CH$FORMULA: ", ""),
                       raw=d.get(b"CH$LINK: INCHIKEY ", ""), smiles=d.get(b"CH$SMILES: ", ""), inchi=d.get(b"CH$IUPAC: ", ""),
                       source=Path(entry.filename).parent.name, adduct=d.get(b"MS$FOCUSED_ION: PRECURSOR_TYPE ", ""),
                       instrument=d.get(b"AC$INSTRUMENT_TYPE: ", ""), date=d.get(b"DATE: ", ""),
                       organism=d.get(b"SP$SCIENTIFIC_NAME: ", ""), compound_class=d.get(b"CH$COMPOUND_CLASS: ", ""),
                       license=d.get(b"LICENSE: ", ""), member=entry.filename)


def main(label):
    RDLogger.DisableLog("rdApp.*")
    files = {"spectraverse101": HERE / "spectraverse.csv.gz",
             "spectraverse103": ROOT / "exp34/spectraverse-1.0.3.csv.gz",
             "massbank": HERE / "massbank_2026_11.zip"}
    path = files[label]
    counts = Counter()
    data = targets()
    wanted_raw = {r["raw"] for r in data}
    wanted_formula = {r["formula"] for r in data}
    wanted_key = {r["truth"] for r in data}
    examples = pd.read_parquet(REPO / "data/train.parquet", columns=["normalized_smiles", "inchikey14"],
                               filters=[("ingest_lib", "=", "enveda-np-examples")]).drop_duplicates()
    controls = {key(s) for s in examples.normalized_smiles}
    screen_formulas = wanted_formula | {CalcMolFormula(Chem.MolFromSmiles(s)) for s in examples.normalized_smiles}
    screen_raw = wanted_raw | set(examples.inchikey14)
    control_hits = set()
    canonical = lru_cache(None)(key)
    hits = defaultdict(list)
    raw_keys = set()
    named_in_2026 = []
    for row in (massbank(path) if label == "massbank" else spectraverse(path)):
        counts["ms2_records"] += 1
        raw = row["raw"][:14]
        if len(raw) == 14:
            raw_keys.add(raw)
        if label == "massbank" and "2026" in row["date"]:
            named_in_2026.append(row)
        if raw not in screen_raw and row["formula"] not in screen_formulas:
            continue
        panel_screen = raw in wanted_raw or row["formula"] in wanted_formula
        counts["same_formula_or_raw"] += panel_screen
        k = canonical(row["smiles"])
        if not k and row.get("inchi", "").startswith("InChI="):
            mol = Chem.MolFromInchi(row["inchi"])
            k = canonical(Chem.MolToSmiles(mol)) if mol is not None else None
        if k in controls:
            control_hits.add(k)
        if k in wanted_key:
            hits[k].append(row)
        elif not k and panel_screen:
            counts["unresolved_in_screen"] += 1
    if counts["ms2_records"] < 10000 or not control_hits:
        raise ValueError(f"Unexpectedly small release inventory: {counts}")
    if named_in_2026:
        pd.DataFrame(named_in_2026).to_parquet(HERE / "massbank_date2026.parquet", index=False)
    summary = {}
    for p in sorted({r["panel"] for r in data}):
        rows = [r for r in data if r["panel"] == p]
        present = [r for r in rows if r["truth"] in hits]
        summary[p] = dict(n=len(rows), present=len(present), misses=sum(r["rank"] == 0 for r in rows),
                          missed_present=[r["mid"] for r in present if r["rank"] == 0],
                          current_top1=sum(r["rank"] == 1 for r in present))
    with path.open("rb") as handle:
        sha = file_digest(handle, "sha256").hexdigest()
    out = dict(sha256=sha, counts=dict(counts), raw_connectivities=len(raw_keys),
               positive_control_unique=len(controls), positive_control_present=len(control_hits),
               records_with_2026_in_date=len(named_in_2026), sources_by_identity=hits, panels=summary)
    (HERE / (label + "_scope.json")).write_text(json.dumps(out, indent=2), encoding="utf8")
    print(label, counts, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release", choices=["massbank", "spectraverse101", "spectraverse103"])
    main(parser.parse_args().release)

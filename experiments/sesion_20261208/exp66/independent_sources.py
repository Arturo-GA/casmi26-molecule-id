"""Count usable independent structures across Spectraverse's separately attributed publications."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import RDLogger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03/panel"))
from build import reference_census, structure, train_census


def massbank_rows(known_np):
    """Keep dated, identified positive/negative records with documented NP membership."""
    from zipfile import ZipFile
    data = pd.read_parquet(HERE / "massbank_date2026.parquet")
    eligible = data[data.raw.str[:14].isin(known_np) & data.adduct.isin(["[M+H]+", "[M-H]-", "[M+Na]+"])]
    out = []
    with ZipFile(HERE / "massbank_2026_11.zip") as archive:
        for row in eligible.itertuples(index=False):
            fields = archive.read(row.member).decode("utf8", errors="replace").splitlines()
            precursor = next((s.split()[-1] for s in fields if s.startswith("MS$FOCUSED_ION: PRECURSOR_M/Z ")), "")
            peak_count = next((s.split()[-1] for s in fields if s.startswith("PK$NUM_PEAK: ")), "0")
            if not precursor or int(peak_count) < 6:
                continue
            name = next((s[9:] for s in fields if s.startswith("CH$NAME: ")), "")
            out.append(dict(SOURCE=row.source, TITLE=row.id, SMILES=row.smiles, INCHIKEY=row.raw,
                            COMPOUND_NAME=name, PRECURSOR_MZ=float(precursor), ADDUCT=row.adduct))
    return pd.DataFrame(out)


def main(source):
    RDLogger.DisableLog("rdApp.*")
    known_np = set(pd.read_parquet(ROOT / "research_wide/catalogue_inputs/natural_products.parquet", columns=["scorer_key"])["scorer_key"])
    if source == "massbank":
        table = massbank_rows(known_np)
    else:
        path = ROOT / "exp34/spectraverse-1.0.3.csv.gz"
        columns = ["SOURCE", "TITLE", "SMILES", "INCHIKEY", "COMPOUND_NAME", "NUM_PEAKS", "PRECURSOR_MZ", "ADDUCT"]
        table = pd.read_csv(path, usecols=columns, low_memory=False)
        table = table[table.SOURCE.str.contains(" et al.,", regex=False) & table.NUM_PEAKS.ge(6)]
        table = table[table.ADDUCT.isin(["[M+H]+", "[M-H]-", "[M+Na]+"])]
    deltas = {"[M+H]+": 1.0072764666, "[M-H]-": -1.0072764666, "[M+Na]+": 22.989220701}
    rows, formulas = defaultdict(list), defaultdict(set)
    for r in table.itertuples(index=False):
        raw, k, f, mass = structure(r.SMILES)
        if not k or raw[:14] != str(r.INCHIKEY)[:14] or not 157 <= mass <= 1159:
            continue
        if abs(r.PRECURSOR_MZ - (mass + deltas[r.ADDUCT])) > max(.005, r.PRECURSOR_MZ * 20e-6):
            continue
        formulas[f].add(k)
        row = dict(smiles=r.SMILES, title=r.TITLE, name=r.COMPOUND_NAME, adduct=r.ADDUCT, measured_mz=r.PRECURSOR_MZ)
        rows[k].append((r.SOURCE, row, None, raw[:14]))
    train, train_stats = train_census(formulas, rows)
    survivors = {f: keys - train for f, keys in formulas.items() if keys - train}
    ref, hashes = reference_census(survivors) if survivors else ({}, {})
    clean = set(rows) - train - set(ref)
    by_source = defaultdict(Counter)
    for k, matches in rows.items():
        for source in set(r[0] for r in matches):
            c = by_source[source]
            c["identities"] += 1
            c["in_train"] += k in train
            c["in_reference_if_absent_train"] += k in ref
            c["independent"] += k in clean
            c["independent_in_np_table"] += k in clean and k in known_np
    out = dict(identities=len(rows), independent=len(clean), independent_in_np_table=len(clean & known_np),
               source_summary=dict(by_source), train_audit=train_stats, reference_hashes=hashes,
               clean={k: dict(np_table=k in known_np, records=[dict(source=s, **r) for s, r, _, _ in rows[k]])
                      for k in sorted(clean)})
    name = "independent_sources.json" if source == "spectraverse" else "independent_massbank.json"
    (HERE / name).write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out["identities"], out["independent"], out["independent_in_np_table"], flush=True)
    for name, counts in sorted(by_source.items()):
        print(name, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", default="spectraverse", choices=["spectraverse", "massbank"])
    main(parser.parse_args().source)

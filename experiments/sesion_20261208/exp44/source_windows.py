"""Count genuine sodium-precursor MS2 windows in the original standards archives."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03/panel"))
from build import input_scans
from ciead_cid import parse, records, name_key

NA = 22.989218


@lru_cache(None)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles or "")
    if not mol or not mol.GetNumAtoms():
        return None, None
    return Descriptors.ExactMolWt(mol), Chem.MolToInchiKey(mol)[:14]


def eligible(precursor, mass, peaks):
    return mass is not None and abs(precursor / (mass + NA) - 1) <= 1e-5 and sum(
        0 < mz < precursor - 1.5 and intensity > 0 for mz, intensity in peaks) >= 3


def sources():
    results = {}
    for source in ("rypar", "nihnp", "tuebingen", "LEAFBOT", "PHENOLICSDB"):
        archive = ROOT / "external"
        exposed = {}
        if source in ("nihnp", "tuebingen"):
            file = archive / ("train_overlap.parquet" if source == "nihnp" else "tuebingen_train_overlap.parquet")
            exposed = pd.read_parquet(file).set_index("query_raw_key").in_train_metric.to_dict()
        sodium = Counter()
        totals = Counter()
        for scan, _ in input_scans(source):
            totals["scans"] += 1
            if scan.get("adduct") != "[M+Na]+":
                continue
            totals["explicit_sodium"] += 1
            mass, raw = structure(scan.get("smiles"))
            try:
                precursor = float(scan["precursor"])
            except (ValueError, TypeError):
                continue
            if eligible(precursor, mass, zip(scan["mz"], scan["intensity"], strict=True)):
                sodium[raw] += 1
        if exposed and set(sodium) - exposed.keys():
            raise ValueError("Unmatched raw identity in the archived exposure audit")
        results[source] = dict(totals, eligible_scans=sum(sodium.values()), eligible_connectivities=len(sodium),
            absent_from_train=sum(not exposed[k] for k in sodium) if exposed else None)
    return results


def ciead():
    data = ROOT / "exp03/panel"
    labels = json.loads((data / "ciead/labels.json").read_bytes())
    names = {name_key(r["name"]): r for r in labels}
    if len(names) != len(labels):
        raise ValueError("Ambiguous standard name")
    sodium = Counter()
    selected = Counter()
    with ZipFile(data / "raw/ciead/Library .sdf.zip") as archive:
        with archive.open("Library .sdf/Pos CID Library.sdf") as member:
            for entry in records(member):
                fields = parse(entry)
                if fields[b"ION MODE"] != b"P" or float(fields[b"COLLISION ENERGY"]) not in (30, 40):
                    continue
                selected["positive_cid"] += 1
                precursor = float(fields[b"PRECURSOR M/Z"])
                mass = float(fields[b"MONOISOTOPIC MASS"])
                if abs(precursor / (mass + NA) - 1) > 1e-5:
                    continue
                selected["mass_matches_sodium"] += 1
                name = name_key(fields[b"NAME"].decode("cp1252", "replace"))
                peaks = [list(map(float,line.split())) for line in fields[b"MASS SPECTRAL PEAKS"].splitlines()]
                if eligible(precursor, mass, peaks) and name in names:
                    truth_mass, _ = structure(names[name]["smiles"])
                    if truth_mass is not None and abs(mass / truth_mass - 1) <= 1e-5:
                        sodium[names[name]["molecule_id"]] += 1
    return dict(selected, in_panel_scans=sum(sodium.values()),in_panel_identities=len(sodium),by_query=sodium)


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.warning")
    result = dict(sources=sources(), ciead=ciead())
    (HERE / "source_windows.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))

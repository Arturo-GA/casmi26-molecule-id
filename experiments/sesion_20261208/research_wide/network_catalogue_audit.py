"""Check frozen public panels against MINE using measured masses only at retrieval."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from itertools import batched
from pathlib import Path
import sys

import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from coverage_trace import MASS_DELTAS, ROOT, heavy_composition, load_json
from standards_feasibility import FILES, authoritative_structures


API = "https://minedatabase.ci.northwestern.edu/mineserver"
DATABASES = ("kegg_lte600_500mcy_2_1_0", "kegg_lte600_500mcy")
PANELS = {"rypar": "exp03/panel", "ciead": "exp03/panel/ciead", "myco": "exp07/myco_panel"}
PROTON = MASS_DELTAS["[M+H]+"]
DA_TOLERANCE = 0.007


def build_queries(metric_key):
    queries, labels = {}, {}
    for panel, folder in PANELS.items():
        truth = pd.read_csv(ROOT / "exp01/results/novel" / f"{panel}_window_truth.csv")
        misses = set(truth.loc[truth[["ice_rank", "lotus_rank"]].isna().all(axis=1), "molecule_id"])
        scans = pd.read_parquet(ROOT / folder / "blind/casmi_blind_panel.parquet",
                                columns=["molecule_id", "precursor_mz", "adduct"])
        scans = scans.loc[scans.molecule_id.isin(misses)].copy()
        scans["mass"] = scans.precursor_mz - scans.adduct.map(MASS_DELTAS)
        measured = scans.groupby("molecule_id").mass.median().dropna()
        if set(measured.index) != misses:
            raise ValueError(f"Missing measured precursor for {panel}")
        queries.update({(panel, qid): mass for qid, mass in measured.items()})
        labels.update({(panel, row["molecule_id"]): row["truth_metric_key"]
                       for row in load_json(ROOT / folder / "labels.json") if row["molecule_id"] in misses})

    authored, _ = authoritative_structures()
    for row in load_json(FILES / "mfsa_selected_ms2.json"):
        sample = row["sample_id"]
        smiles = authored[sample]["smiles"]
        exact_mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))
        # Recover the observed precursor from the archived median ppm relative to its expected value.
        measured_ppm = row["adducts"]["[M+H]+"]["median_ppm"]
        queries["mfsa", sample] = (exact_mass + PROTON) * (1 + measured_ppm * 1e-6) - PROTON
        labels["mfsa", sample] = metric_key(smiles)
    if set(queries) != set(labels) or len(queries) != 44:
        raise ValueError("External panel membership changed")
    return queries, labels


def search(database, neutral_masses):
    # A single consistent neutral-mass search expressed in the API's [M-H]- coordinate.
    text = "\n".join(f"{mass - PROTON:.8f}" for mass in neutral_masses)
    payload = {"tolerance": 1000 * DA_TOLERANCE, "ppm": False, "text": text, "text_type": "form",
               "charge": False, "adducts": ["[M-H]-"], "models": [], "halogens": False}
    url = f"{API}/ms-adduct-search/{database}"
    try:
        response = requests.post(url, json=payload, timeout=(6, 30))
        receipt = {"url": url, "payload": payload, "http": response.status_code,
                   "bytes": len(response.content), "response_sha256": sha256(response.content).hexdigest()}
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list) or any("SMILES" not in row for row in rows):
            raise ValueError("Response differs from documented candidate list")
        receipt["rows"] = len(rows)
        return receipt, [{k: row.get(k) for k in ("Formula", "SMILES", "Inchikey", "MINE_id", "KEGG_id",
                                                  "peak_name", "native_hit", "product_of_native_hit")}
                         for row in rows]
    except (requests.RequestException, ValueError) as error:
        return {"url": url, "payload": payload, "error": str(error)}, None


def audit(database, queries, labels, metric_key, compositions=None):
    # Controls published by MINE ([M-H]- 259.022442) and caffeine (KEGG C07481).
    controls = {"galactose_phosphate": (259.022442 + PROTON, "HXXFSFRBOHSIMQ"),
                "caffeine": (194.08037556, "RYYVLZVUVIJVGH")}
    control_receipt, control_rows = search(database, [mass for mass, _ in controls.values()])
    if control_rows is None:
        return {"control": control_receipt}
    control_receipt["keys_seen"] = sorted({r["Inchikey"].split("-")[0] for r in control_rows if r["Inchikey"]}
                                          & {key for _, key in controls.values()})
    if not control_receipt["keys_seen"]:
        return {"control": control_receipt}

    receipts, rows = [], {}

    def run_batch(batch):
        receipt, returned = search(database, batch)
        if returned is None:
            return [(receipt, returned), *(search(database, [mass]) for mass in batch)]
        return [(receipt, returned)]

    with ThreadPoolExecutor(max_workers=2) as executor:
        for runs in executor.map(run_batch, batched(sorted(set(queries.values())), 4)):
            for receipt, returned in runs:
                receipts.append(receipt)
                print(database, receipt.get("rows", receipt.get("error")), flush=True)
                if returned is None:
                    continue
                for peak in receipt["payload"]["text"].splitlines():
                    rows[float(peak)] = []
                for item in returned:
                    peak = float(item["peak_name"])
                    rows[peak].append(item)

    invalid, details = 0, []
    for (panel, qid), neutral_mass in queries.items():
        reported = rows.get(float(f"{neutral_mass - PROTON:.8f}"))
        result = {"panel": panel, "query": qid, "neutral_mass": neutral_mass, "retrieved": reported is not None}
        if reported is not None:
            candidates, matches = set(), []
            for obj in reported:
                structure = Chem.MolFromSmiles(obj["SMILES"] or "")
                if structure is None:
                    invalid += 1
                    continue
                exact = rdMolDescriptors.CalcExactMolWt(structure)
                ppm = 1e6 * (exact / neutral_mass - 1)
                if abs(ppm) > 10:
                    continue
                if compositions is not None:
                    raw_key = obj["Inchikey"] or Chem.MolToInchiKey(structure)
                    if raw_key:
                        candidates.add(raw_key[:14])
                    if tuple(sorted(atom.GetAtomicNum() for atom in structure.GetAtoms() if atom.GetAtomicNum() > 1)) != compositions[panel, qid]:
                        continue
                key = metric_key(obj["SMILES"])
                if not key:
                    invalid += 1
                    continue
                if compositions is None:
                    candidates.add(key)
                if key == labels[panel, qid]:
                    matches.append({**obj, "mass_error_ppm": ppm})
            result.update({"window_api_rows": len(reported), "unique_candidates_10ppm": len(candidates),
                           "possible_mass_window_clipped": 10e-6 * neutral_mass > DA_TOLERANCE,
                           "exact_matches": matches})
        details.append(result)
    summary = defaultdict(Counter)
    for row in details:
        summary[row["panel"]].update({"total": 1, "retrieved": row["retrieved"],
                                      "with_cands": bool(row.get("unique_candidates_10ppm")),
                                      "exact": bool(row.get("exact_matches"))})
    return {"control": control_receipt, "requests": receipts, "invalid_structures": invalid,
            "count_key_type": "raw_connectivity" if compositions is not None else "official_metric",
            "summary": summary, "queries": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-repo", required=True, type=Path)
    parser.add_argument("--quick", action="store_true", help="Use raw connectivity for counts and canonicalize potential matches")
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key

    RDLogger.DisableLog("rdApp.*")
    queries, labels = build_queries(metric_key)
    compositions, filename = None, "mine_mass_coverage.json"
    if args.quick:
        # Canonical tautomerization preserves the set of heavy atoms. Local labels
        # are used only here, after the measured-mass retrieval design is fixed.
        compositions = {(panel, row["molecule_id"]): heavy_composition(row["smiles"])
                        for panel, folder in PANELS.items() for row in load_json(ROOT / folder / "labels.json")}
        authored, _ = authoritative_structures()
        compositions.update({("mfsa", qid): heavy_composition(authored[qid]["smiles"])
                             for panel, qid in queries if panel == "mfsa"})
        filename = "mine_mass_coverage_fast.json"
    results = {}
    for database in DATABASES:
        results[database] = audit(database, queries, labels, metric_key, compositions)
        (FILES / filename).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(database, dict(results[database].get("summary", {})), flush=True)
        if all(row["retrieved"] for row in results[database].get("queries", [])) and "summary" in results[database]:
            break


if __name__ == "__main__":
    main()

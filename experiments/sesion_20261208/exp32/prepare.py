"""Prepare label-blind FLARE inputs with the authors' peak assignment and the CASMI mass windows."""
import argparse
from collections import Counter
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import ModuleType
import json
import sqlite3
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UP = HERE / "upstream/flare"
sys.path[:0] = [str(ROOT / "exp15"), str(ROOT / "exp09/runtime")]
from audit_lists import PANELS, digest
from metric_key import metric_key


def upstream_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def assignment():
    package = ModuleType("flare_peak_tools")
    package.__path__ = [str(UP / "subformula_assign/utils")]
    sys.modules[package.__name__] = package
    upstream_module("flare_peak_tools.chem_utils", UP / "subformula_assign/utils/chem_utils.py")
    return upstream_module("flare_peak_tools.spectra_utils", UP / "subformula_assign/utils/spectra_utils.py")


@lru_cache(None)
def compound(smiles):
    if "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2 or any(a.GetDegree() == 0 for a in mol.GetAtoms()):
        return None
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    isomeric = Chem.MolToSmiles(mol)
    stereo_count = sum(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
    stereo_count += sum(b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
                        for b in mol.GetBonds())
    return rdMolDescriptors.CalcMolFormula(mol), canonical, isomeric, stereo_count


@lru_cache(None)
def canonical_tautomer(smiles):
    mol = Chem.MolFromSmiles(smiles)
    tautomer = TAUTOMERS.Canonicalize(mol)
    return Chem.MolToSmiles(tautomer)


TAUTOMERS = rdMolStandardize.TautomerEnumerator()


def candidate_representations(by_key, formula, keys):
    primary, stereo, tautomer = {}, {}, {}
    for key, by_topology in by_key.items():
        original = min(by_topology)
        primary[key] = original
        stereo[key] = by_topology[original][1]
        forms = {original: stereo[key]}
        standard = compound(canonical_tautomer(stereo[key]))
        if standard and standard[0] == formula and standard[1] not in forms:
            iso = standard[2]
            if iso not in keys:
                keys[iso] = metric_key(iso)
            if keys[iso] == key:
                forms[standard[1]] = by_topology.get(standard[1], (0, iso))[1]
        for topology in sorted(by_topology.keys() - forms.keys())[:2]:
            forms[topology] = by_topology[topology][1]
        if len(forms) > 1:
            tautomer[key] = list(forms.values())
    return primary, {k: s for k, s in stereo.items() if s != primary[k]}, tautomer


def load_tokens(assigned, formula, precursor, max_mz=1000):
    """Port of Subformula_Loader.load_mist_data followed by the m/z cutoff."""
    masses = np.asarray(assigned["mz"], dtype=float)
    formulas = np.asarray(assigned["formula"])
    intensities = np.array(assigned["ms2_inten"], dtype=float)
    matches = np.flatnonzero(formulas == formula)
    if len(matches):
        intensities[matches[0]] = 1.1
    else:
        masses = np.append(masses, precursor)
        formulas = np.append(formulas, formula)
        intensities = np.append(intensities, 1.1)
    return [[str(formulas[i]), float(intensities[i])] for i in masses.argsort() if masses[i] <= max_mz]


def main(out_dir, sensitivities):
    RDLogger.DisableLog("rdApp.*")
    tools = assignment()
    db_path = ROOT / "exp01/results/metric_keys.sqlite"
    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
        keys = dict(db.execute("SELECT s,k FROM metric"))
    receipts = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for panel, (base, source) in PANELS.items():
        parquet = source / "blind/casmi_blind_panel.parquet"
        assert digest(parquet) == json.loads((source / "blind/blind_manifest.json").read_bytes())["sha256"]
        form_path = ROOT / f"exp11/results/{panel}_sim_predictions.csv"
        f = pd.read_csv(form_path).dropna(subset="sim_consensus")
        formulas = f.loc[f.protonated & f.median_mass.between(157,500)].set_index("molecule_id").sim_consensus
        base_path = base / "replay_ranked.csv"
        assert digest(base_path) == json.loads((base / "replay_audit.json").read_bytes())["final_sha"]
        bases = pd.read_csv(base_path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles
        sources = {kind: ROOT / f"exp01/results/novel/{panel}_{kind}_ranked.parquet" for kind in ("lotus","ice")}
        windows = {kind: {mid: rows for mid,rows in pd.read_parquet(path).groupby("molecule_id")} for kind,path in sources.items()}
        spectra = pd.read_parquet(parquet).query("adduct == '[M+H]+'")
        prepared = {}
        counters = Counter()
        for mid, scans in spectra.groupby("molecule_id", sort=True):
            if mid not in formulas:
                continue
            formula = formulas.at[mid]
            candidates = list(bases.at[mid].split(";"))
            isdb_ranks = {}
            for source_name, lookup in windows.items():
                if mid not in lookup:
                    continue
                group = lookup[mid]
                candidates.extend(group.smiles)
                if source_name == "lotus":
                    for row in group.itertuples():
                        if row.score > 0:
                            isdb_ranks[row.metric_key] = int((group.score >= row.score).sum())
            by_key = {}
            for smi in candidates:
                smi = smi.strip()
                entry = compound(smi)
                counters["multicomponent_rows"] += "." in smi
                if entry and entry[0] == formula:
                    if smi not in keys:
                        keys[smi] = metric_key(smi)
                    k = keys[smi]
                    _, canon, iso, stereo_count = entry
                    if k:
                        group = by_key.setdefault(k, {})
                        choice = (-stereo_count, iso)
                        if canon not in group or choice < group[canon]:
                            group[canon] = choice
            if not by_key:
                continue
            if sensitivities:
                usable, stereo, tautomer = candidate_representations(by_key, formula, keys)
            else:
                usable = {k: min(topology) for k, topology in by_key.items()}
            views = []
            for row in scans.itertuples():
                if not 157 <= row.precursor_mz - 1.0072764666 <= 500:
                    continue
                peaks = np.column_stack((row.ms2_mzs, row.ms2_normalized_intensities)).astype(float)
                inp = tools.process_spec_file({"parentmass":row.precursor_mz}, [("scan",peaks)])
                assigned = tools.get_output_dict(row.spectrum_id, inp, formula, "ppm", 20, row.adduct)["output_tbl"]
                if not assigned or not any(s != formula for s in assigned["formula"]):
                    counters["unassigned_scans"] += 1
                    continue
                counters["views_with_duplicate_tokens"] += len(set(assigned["formula"])) < len(assigned["formula"])
                views.append(load_tokens(assigned, formula, row.precursor_mz))
            if views:
                prepared[mid] = dict(formula=formula, views=views, candidates=usable,
                                     isdb={k:isdb_ranks[k] for k in usable if k in isdb_ranks})
                if sensitivities:
                    prepared[mid].update(stereo=stereo, tautomer=tautomer)
                    counters["stereo_pairs"] += len(stereo)
                    counters["tautomer_pairs"] += len(tautomer)
                    counters["tautomer_extra_graphs"] += sum(len(options) - 1 for options in tautomer.values())
        out = out_dir / f"{panel}_inputs.json"
        out.write_text(json.dumps(prepared, separators=(",",":"), sort_keys=True), encoding="utf-8")
        receipts[panel] = dict(molecules=len(prepared), scans=sum(len(x["views"]) for x in prepared.values()),
                               pairs=sum(len(x["candidates"]) for x in prepared.values()), source_sha=digest(parquet),
                               native_sha=digest(base_path), formula_sha=digest(form_path),
                               windows_sha={k:digest(v) for k,v in sources.items()}, inputs_sha=digest(out), **counters)
        print(panel, receipts[panel]["molecules"], receipts[panel]["scans"], receipts[panel]["pairs"], flush=True)
    (out_dir / "input_freeze.json").write_text(json.dumps(dict(panels=receipts, protocol=digest(HERE/"PROTOCOL.md"),
            correction_protocol=digest(HERE/"CORRECCION.md"), sensitivities=sensitivities,
            source=digest(Path(__file__)), release=digest(HERE/"upstream.json")), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "corrected")
    parser.add_argument("--sensitivities", action="store_true")
    args = parser.parse_args()
    main(args.out_dir, args.sensitivities)

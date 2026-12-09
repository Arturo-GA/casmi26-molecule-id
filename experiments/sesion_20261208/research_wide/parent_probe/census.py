"""Replay the submitted parent probe up to generation, then measure its local ceiling."""

import argparse
import ast
from collections import Counter
from functools import cache
from hashlib import file_digest
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ROOT / "exp01/data/ice"
NOTEBOOK = ROOT / ("exp01/data/ice_provenance/casmi26-parent-channel-probe/"
                   "casmi26-parent-channel-probe.ipynb")
PANEL = {"rypar": ROOT / "exp03/panel", "ciead": ROOT / "exp03/panel/ciead",
         "myco": ROOT / "exp07/myco_panel"}
BASE = {"rypar": ROOT / "exp03/base531/results", "ciead": ROOT / "exp03/base531/ciead/results",
        "myco": ROOT / "exp07/base531/results"}
sys.path.insert(0, str(ROOT / "exp01/competition_candidate/runtime"))
from metric_key import metric_key

canonical = cache(metric_key)


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def inputs(panel):
    folder = PANEL[panel] / "blind"
    blind = folder / "casmi_blind_panel.parquet"
    assert sha(blind) == json.loads((folder / "blind_manifest.json").read_bytes())["sha256"]
    hashes = json.loads((LIBRARY / "BUILD.json").read_bytes())["sha256"]
    verified = [LIBRARY / file for file in hashes if file != "parents.parquet"]
    assert all(sha(path) == hashes[path.name] for path in verified)
    return blind, {str(p.relative_to(ROOT)): sha(p) for p in (*verified, NOTEBOOK, blind, Path(__file__))}


def load_embedded():
    notebook = json.loads(NOTEBOOK.read_bytes())
    cell = ast.parse("".join(notebook["cells"][0]["source"]))
    literals = {node.targets[0].id: ast.literal_eval(node.value) for node in cell.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("CODE", "SHA")}
    src = HERE / "archived_probe"
    src.mkdir(exist_ok=True)
    for file in ("lib.py", "derive.py", "channel.py"):
        path = src / file
        value = literals["CODE"][file].encode("utf-8")
        if not path.is_file():
            path.write_bytes(value)
        elif path.read_bytes() != value:
            raise ValueError(f"Conflict with existing probe source {path}")
        assert sha(path) == literals["SHA"][file]
    sys.path.insert(0, str(src))
    import channel

    return channel


def predict(panel, dest):
    blind, hashes = inputs(panel)
    c = load_embedded()
    parents = c.ParentLibrary(LIBRARY)
    spectra = pd.read_parquet(blind)
    protonated = spectra.loc[spectra.adduct.eq(c.HPLUS)]
    edits = c.L.edit_table()
    records = []
    start = time.monotonic()
    for mid, group in protonated.groupby("molecule_id", sort=True):
        rows = [(float(p), m, i) for p, m, i in zip(group.precursor_mz, group.ms2_mzs,
                group.ms2_normalized_intensities, strict=True)]
        result = c.stage_parents(dict(id=mid, rows=rows), parents, edits)
        records.append(dict(molecule_id=mid, has_consensus=result["qc"] is not None,
                            mass_feasible_parents=result["n_parents"], parents=result["top"],
                            products=result["cands"]))
        if len(records) % 25 == 0:
            print(panel, len(records), round(time.monotonic() - start), flush=True)
    payload = dict(queries=spectra.molecule_id.nunique(), records=records, sha256=hashes)
    with dest.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, sort_keys=True, separators=(",", ":"))
    print(panel, sha(dest), len(records), round(time.monotonic()-start, 2), flush=True)


def select_truth(panel, blind, predictions):
    labels = pd.read_json(PANEL[panel] / "labels.json").set_index("molecule_id")
    assert set(labels.index) == set(blind.molecule_id) and len(labels) == predictions["queries"]
    directory = BASE[panel]
    replay = directory / "replay_ranked.csv"
    native, virtual, native_analog = None, None, None
    if replay.is_file():
        receipt = json.loads((directory / "replay_audit.json").read_bytes())
        assert sha(replay) == receipt["final_sha"]
        native = pd.read_csv(replay).set_index("molecule_id").smiles
        assert set(labels.index) == set(native.index)
    if (directory / "vt_lists.json").is_file():
        virtual = json.loads((directory / "vt_lists.json").read_bytes())
    if (directory / "analog_cands.json").is_file():
        native_analog = json.loads((directory / "analog_cands.json").read_bytes())
    return labels, native, virtual, native_analog


def ranked_without_product_sim(products, pool):
    ordered = sorted(products, key=lambda c: (-c["parent_ev"], c["smiles"]))
    selected, seen = [], set()
    for c in ordered:
        key = canonical(c["smiles"])
        if key and key not in pool and key not in seen:
            selected.append(key)
            seen.add(key)
        if len(selected) == 25:
            break
    return selected


@cache
def heavy_composition(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return tuple(sorted(Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() > 1).items()))


def rank_or_zero(values, key):
    return values.index(key) + 1 if key in values else 0


def score(panel, path):
    blind_path, hashes = inputs(panel)
    predictions = json.loads(path.read_bytes())
    assert predictions["sha256"] == hashes
    labels, native, vt, native_analog = select_truth(panel, pd.read_parquet(blind_path), predictions)
    pool = {k.decode() for k in np.load(LIBRARY / "pool_keys.npy")}
    result = []
    for query in predictions["records"]:
        mid, products = query["molecule_id"], list(query["products"].values())
        gold, gold_smi = labels.at[mid, "truth_metric_key"], labels.at[mid, "smiles"]
        gold_atoms = heavy_composition(gold_smi)
        hits = [c for c in products if heavy_composition(c["smiles"]) == gold_atoms
                and gold == canonical(c["smiles"])]
        base_rank = (rank_or_zero([canonical(s) for s in native[mid].split(";") if s.strip()], gold)
                     if native is not None else None)
        virtual_rank = (rank_or_zero([canonical(s) for s in vt.get(mid, {}).get("smiles", [])], gold)
                        if vt is not None else None)
        analog_hit = (gold in {canonical(s) for s in native_analog.get(mid, {}).get("smiles", {}).values()}
                      if native_analog is not None else None)
        parent = min(hits, key=lambda c: c["parent_rank"], default=None)
        rank = rank_or_zero(ranked_without_product_sim(products, pool), gold) if hits and gold not in pool else 0
        result.append(dict(molecule_id=mid, has_consensus=query["has_consensus"], products=len(products),
                           gold_in_pool=gold in pool, gold_generated=bool(hits), base_rank=base_rank,
                           virtual_rank=virtual_rank, analog_hit=analog_hit, parent_only_rank=rank,
                           parent_if_exact=parent, name=labels.at[mid,"name"] if hits else None))
    totals = dict(n=len(labels), protonated=len(result), with_consensus=sum(r["has_consensus"] for r in result),
                  queries_with_products=sum(r["products"] > 0 for r in result), products=sum(r["products"] for r in result),
                  exact_before_pool_filter=sum(r["gold_generated"] for r in result),
                  exact_after_pool_filter=sum(r["gold_generated"] and not r["gold_in_pool"] for r in result),
                  exact_missing_from_base=sum(r["base_rank"] == 0 and r["gold_generated"] and not r["gold_in_pool"]
                                              for r in result) if native is not None else None,
                  exact_missing_from_virtual=sum(r["virtual_rank"] == 0 and r["gold_generated"] and not r["gold_in_pool"]
                                                 for r in result) if vt is not None else None,
                  parent_only_rescues=sum(r["base_rank"] == 0 and r["parent_only_rank"] > 0 for r in result)
                  if native is not None else None)
    out = HERE / f"{panel}_census.json"
    out.write_text(json.dumps(dict(prediction_sha256=sha(path), summary=totals, rows=result), indent=2), encoding="utf-8")
    print(panel, totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANEL)
    parser.add_argument("phase", choices=("predict", "score"))
    args = parser.parse_args()
    assert rdBase.rdkitVersion == "2026.03.3"
    globals()[args.phase](args.panel, HERE / f"{args.panel}_blind_generation.json")

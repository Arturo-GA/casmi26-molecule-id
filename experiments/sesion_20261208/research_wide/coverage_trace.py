"""Retrospective connectivity trace on the frozen, external Rypar or CIeaD panel."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "research_wide/catalogue_inputs"
PANELS = {
    "rypar": (ROOT / "exp03/panel", ROOT / "exp03/base531/results", 43),
    "ciead": (ROOT / "exp03/panel/ciead", ROOT / "exp03/base531/ciead/results", 200),
}
POOL = "casmi26-v2-pool/pool_meta.parquet"
CORE_MASS = "casmi26-pubchem-tier/pc_mass.npy"
MOUNTED = PANELS["rypar"][1] / "v43_mounted_input_hashes.json"
MOUNT_HASH_BLOCK = 4 * 1024 * 1024
MASS_DELTAS = {"[M+H]+": 1.00727645218, "[M-H]-": -1.00727645218,
               "[M+Na]+": 22.989220701, "[M+K]+": 38.9631580501,
               "[M+NH4]+": 18.03382555318, "[M-H2O+H]+": -17.00328823156,
               "[M-2H2O+H]+": -35.0138529153, "[M-H2O-H]-": -19.01784113592,
               "[M+CH2O2-H]-": 44.99820285116, "[M+Cl]-": 34.9694012599}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def mounted_catalogue():
    raw = load_json(MOUNTED)
    selected = {r["path"].split("/", 6)[6]: r for r in raw if r["path"].count("/") >= 6}
    bundle = load_json(INPUTS / "MANIFEST.json")
    expected = {value["path"]: value["sha256"] for value in bundle["files"].values()}
    expected[CORE_MASS] = expected["pubchem_tier__pc_mass.npy"]
    return selected, expected


def check_external(path, relative, selected, expected):
    row = selected[relative]
    if path.stat().st_size != row["bytes"]:
        raise ValueError(f"Wrong bytes for {path}")
    full = sha256(path)
    if "sha256" in row and full != row["sha256"]:
        raise ValueError(f"Wrong full mounted SHA-256 for {path}")
    if relative in expected and full != expected[relative]:
        raise ValueError(f"Wrong source-manifest SHA-256 for {path}")
    if "sha256_head_tail" in row:
        with path.open("rb") as handle:
            head = handle.read(MOUNT_HASH_BLOCK)
            handle.seek(-MOUNT_HASH_BLOCK, 2)
            digest = hashlib.sha256(head + handle.read(MOUNT_HASH_BLOCK)).hexdigest()
        if digest != row["sha256_head_tail"]:
            raise ValueError(f"Wrong mounted head/tail SHA-256 for {path}")
    return {"sha256": full, "bytes": path.stat().st_size, "runtime": row["path"],
            "verification": "full" if ("sha256" in row or relative in expected) else "runtime_first_last_4MiB"}


@lru_cache(maxsize=150_000)
def heavy_composition(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return tuple(sorted(atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)) if mol else None


def first_rank(smiles, label, metric_key):
    composition = heavy_composition(label["smiles"])
    return next((rank for rank, candidate in enumerate(smiles, 1)
                 if heavy_composition(candidate) == composition and metric_key(candidate) == label["truth_metric_key"]), None)


def csv_stage(path, labels, audit):
    rows = pd.read_csv(path, keep_default_na=False, dtype=str)
    if len(rows) != len(labels) or set(rows.molecule_id) != set(labels):
        raise ValueError(f"Bad panel identifiers in {path}")
    audit[path.name] = {"sha256": sha256(path), "verification": "panel_complete_local"}
    return {row.molecule_id: row.smiles.split(";") for row in rows.itertuples()}


def replay_stages(folder, labels, manifest, audit):
    stages = {}
    final = folder / "replay_ranked.csv"
    if final.exists():
        replay = load_json(folder / "replay_audit.json")
        if replay["query_sha"] != manifest["sha256"] or replay["final_sha"] != sha256(final):
            raise ValueError("Replay or query hash mismatch")
        stages["final"] = csv_stage(final, labels, audit)
        audit[final.name]["verification"] = "replay_receipt"
    e004 = folder / "e004_candidate_inputs.json"
    if e004.exists():
        observer = load_json(folder / "e004_verification.json")
        if observer["hashes"]["e004_candidate_inputs.json"] != sha256(e004):
            raise ValueError("E004 candidate export hash mismatch")
        audit[e004.name] = {"sha256": sha256(e004), "verification": "E004_receipt"}
        block = load_json(e004)
        stages.update({key: block.get(field, {}) for key, field in {
            "e1_initial": "base_tail", "prefusion": "prefusion", "fusion_overflow": "fusion_overflow"}.items()})
        stages["engine2_export"] = {qid: record.get("smiles", []) for qid, record in block.get("engine2", {}).items()}
        stages["pubchem_export"] = {qid: record.get("pc", []) for qid, record in block.get("pubchem", {}).items()}
    mid_stages = sorted(set(folder.glob("submission_pre_*.csv")) | set(folder.glob("submission_before_*.csv")))
    for path in mid_stages:
        stages[path.stem] = csv_stage(path, labels, audit)
    extra = {"eng_lists.json": ("engine2_raw_local", "smiles"),
             "pc_lists.json": ("pubchem_raw_local", "pc"),
             "vt_lists.json": ("virtual_tier_raw_local", "smiles"),
             "replay_engine1_prephysical.json": ("e1_p5_expanded_local", "smiles")}
    for filename, (key, field) in extra.items():
        path = folder / filename
        if path.is_file():
            d = load_json(path)
            audit[path.name] = {"sha256": sha256(path), "verification": "no_external_hash"}
            stages[key] = {qid: row[field] for qid, row in d.items()}
    analog = folder / "analog_cands.json"
    if analog.is_file():
        d = load_json(analog)
        audit[analog.name] = {"sha256": sha256(analog), "verification": "no_external_hash"}
        stages["analog_raw_reconstructed_local"] = {
            qid: [row["smiles"][key] for key in sorted(row["cands"], key=lambda k: (-row["cands"][k], k))
                  if key in row["smiles"]] for qid, row in d.items()
        }
    return stages


def query_targets(panel, manifest):
    path = panel / "blind/casmi_blind_panel.parquet"
    if sha256(path) != manifest["sha256"]:
        raise ValueError("Frozen query hash mismatch")
    scans = pd.read_parquet(path, columns=["molecule_id", "precursor_mz", "adduct"])
    neutral = scans.precursor_mz - scans.adduct.map(MASS_DELTAS)
    return neutral.groupby(scans.molecule_id).median().dropna().to_dict()


def table(frame, key, smiles, mass):
    data = frame.rename(columns={key: "key", smiles: "smiles", mass: "mass"})
    return data.dropna(subset=["smiles", "mass"]).sort_values("mass").reset_index(drop=True)


class CoconutUnpickler(pickle.Unpickler):
    """Read only the NumPy arrays and primitive containers in the pinned export."""

    def find_class(self, module, name):
        allowed = {("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected global in COCONUT metadata: {module}.{name}")
        return allowed[module, name]


def inventories(pin):
    sources = {}
    main = pd.read_parquet(pin(POOL), columns=["key", "smiles", "mass", "src"])
    sources["main_pool"] = table(main, "key", "smiles", "mass")
    sources["main_pool_coconut"] = sources["main_pool"].loc[sources["main_pool"].src.isin([2, 3])]
    npknowledge = pd.read_parquet(pin("natural_products.parquet"), columns=["scorer_key", "smiles", "mono_mass", "in_lotus", "in_npatlas"])
    for source in ("lotus", "npatlas"):
        sources[f"mounted_{source}"] = table(npknowledge.loc[npknowledge[f"in_{source}"]], "scorer_key", "smiles", "mono_mass")
    local_lotus = ROOT / "exp05/data/lotus_structures.parquet"
    sources["standalone_lotus"] = table(pd.read_parquet(local_lotus, columns=["raw_key", "smiles", "mass"]), "raw_key", "smiles", "mass")
    local_atlas = ROOT / "exp07/raw/np_atlas_2024_09.tsv"
    atlas = pd.read_csv(local_atlas, sep="\t", usecols=["compound_inchikey", "compound_smiles", "compound_accurate_mass"])
    atlas["compound_inchikey"] = atlas.compound_inchikey.str.slice(0, 14)
    sources["standalone_npatlas"] = table(atlas, "compound_inchikey", "compound_smiles", "compound_accurate_mass")
    local = [local_lotus, local_atlas]
    coconut_release = INPUTS / "coconut_csv_lite-12-2026.zip"
    if coconut_release.exists():
        with ZipFile(coconut_release) as archive, archive.open("coconut_csv_lite-12-2026.csv") as handle:
            current = pd.read_csv(handle, usecols=["canonical_smiles", "standard_inchi_key", "exact_molecular_weight"])
        current["standard_inchi_key"] = current.standard_inchi_key.str.slice(0, 14)
        sources["current_coconut"] = table(current, "standard_inchi_key", "canonical_smiles", "exact_molecular_weight")
        local.append(coconut_release)
    for source in ("delta", "growth"):
        f = pd.read_csv(pin(f"{source}_pubchem_tier.csv"), usecols=["ik14", "smiles", "mass"])
        sources[f"pc_{source}"] = table(f, "ik14", "smiles", "mass")
    coco_meta = INPUTS / "coconut-casmi26-candidates/coco_meta.pkl"
    if coco_meta.exists():
        pin("coconut-casmi26-candidates/coco_meta.pkl")
        with coco_meta.open("rb") as handle:
            coco = CoconutUnpickler(handle).load()
        masses = np.load(pin("coconut-casmi26-candidates/coco_mass.npy"), allow_pickle=False)
        sources["engine2_coconut"] = table(pd.DataFrame({"key": coco["keys"], "smiles": coco["smiles"], "mass": masses}),
                                           "key", "smiles", "mass")
    return sources, local


def all_matches(frame, labels, targets, metric_key):
    target_keys = {r["truth_metric_key"] for r in labels.values()} | {r["query_raw_key"] for r in labels.values()}
    indices_by_key = frame.loc[frame.key.isin(target_keys)].groupby("key").indices
    keyed = frame.loc[frame.key.isin(target_keys)].reset_index(drop=True)
    mass = frame.mass.to_numpy()
    out = {}
    for qid, label in labels.items():
        target = targets.get(qid)
        keys = {label["truth_metric_key"], label["query_raw_key"]}
        slices = {} if target is None else {ppm: np.searchsorted(mass, [target * (1 - ppm / 1e6), target * (1 + ppm / 1e6)],
                                                                    side="left") for ppm in (10, 30)}
        pool = frame.iloc[slice(*slices[30])] if slices else frame.iloc[0:0]
        positions = [pos for key in keys for pos in indices_by_key.get(key, ())]
        known = pd.concat([keyed.iloc[positions], pool]).drop_duplicates(subset=["smiles", "mass"])
        truth_composition = heavy_composition(label["smiles"])
        compatible = known.loc[known.smiles.map(lambda smiles: heavy_composition(smiles) == truth_composition)]
        hits = compatible.loc[compatible.smiles.map(metric_key) == label["truth_metric_key"]]
        errors = [] if target is None else ((hits.mass / target - 1) * 1e6).tolist()
        out[qid] = {"found_metric": bool(len(hits)), "ppm": min(errors, key=abs, default=None),
                    "n10": int(slices[10][1] - slices[10][0]) if slices else None,
                    "n30": int(slices[30][1] - slices[30][0]) if slices else None,
                    "sources": sorted({int(v) for v in hits.src}) if "src" in hits else None}
    return out


def prefix_index(rows):
    first = rows[:, :4].astype(np.uint32)
    return ((first[:, 0] & 31) << 15) | ((first[:, 1] & 31) << 10) | ((first[:, 2] & 31) << 5) | (first[:, 3] & 31)


def pc_key_rows(keys, sought):
    lookup = np.zeros(1 << 20, dtype=bool)
    encoded = np.array(sorted(sought), dtype="S14").view(np.uint8).reshape((-1, 14))
    lookup[prefix_index(encoded)] = True
    found = defaultdict(list)
    batch = 1_000_000
    for start in range(0, len(keys), batch):
        group = keys[start:start + batch]
        indexes = np.flatnonzero(lookup[prefix_index(group.view(np.uint8).reshape((-1, 14)))])
        for idx in indexes:
            value = bytes(group[idx])
            if value in sought:
                found[value].append(start + int(idx))
    return found


def frozen_pubchem(pin, labels, targets):
    path = pin(CORE_MASS)
    mass = np.load(path, mmap_mode="r", allow_pickle=False)
    keys = np.load(pin("pc_ik14.npy"), mmap_mode="r", allow_pickle=False)
    tier = load_json(pin("tier_match.json"))
    if mass.shape != keys.shape or len(keys) != tier["tier_rows"] or keys.dtype != np.dtype("S14"):
        raise ValueError("Frozen PubChem arrays are not row aligned")
    selected = {qid: {label[k].encode("ascii") for k in ("query_raw_key", "truth_metric_key")}
                for qid, label in labels.items()}
    matches = pc_key_rows(keys, set().union(*selected.values()))
    unknown = tier["tier_rows"] - tier["matched"]
    out = {}
    for qid, sought in selected.items():
        rows = sorted({idx for key in sought for idx in matches.get(key, ())})
        target = targets.get(qid)
        lo, hi = (0, 0) if target is None else np.searchsorted(mass, [target * 0.99999, target * 1.00001])
        hits = [] if target is None else [(mass[idx] / target - 1) * 1e6 for idx in rows]
        out[qid] = {"pc_core_key_rows": len(rows), "pc_core_key_ppm": min(hits, key=abs, default=None),
                    "pc_core_window_n10": int(hi - lo) if target is not None else None,
                    "pc_core_unmatched_index_rows_global": unknown}
    return out


def fetch_simulators(panel):
    path = ROOT / f"exp01/results/novel/{panel}_window_truth.csv"
    rows = pd.read_csv(path).set_index("molecule_id")
    return rows[["lotus_rank", "ice_rank"]].rename(columns={"lotus_rank": "simulated_isdb_rank", "ice_rank": "simulated_ice_rank"})


def coverage_stage_row(label, qid, stages, metric_key):
    out = {}
    for stage, rows in stages.items():
        out[f"{stage}_rank"] = first_rank(rows.get(qid, ()), label, metric_key)
        out[f"{stage}_n"] = len(rows[qid]) if qid in rows else None
    return out


def coverage_row(label, qid, stages, catalogue, pc, current, target, metric_key):
    truth = label["truth_metric_key"]
    exact = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(label["smiles"]))
    out = {"molecule_id": qid, "name": label["name"], "truth_key": truth, "neutral_mass": target,
           "exact_mass": exact, "theoretical_mass_error_ppm": None if target is None else (exact / target - 1) * 1e6}
    out.update(coverage_stage_row(label, qid, stages, metric_key))
    for name, result in catalogue.items():
        record = result[qid]
        for field, item in record.items():
            out[f"{name}_{field}"] = item
    out.update(pc[qid])
    if current and qid in current["checks"]:
        out["pubchem_current_status"] = current["checks"][qid]["status"]
        out["pubchem_current_cids"] = ";".join(map(str, current["checks"][qid]["cids"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--historical-repo", type=Path, required=True)
    parser.add_argument("--refresh-stages", action="store_true", help="Reuse an existing catalogue census for the same frozen panel")
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key as key

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("The audit requires the official metric RDKit version")
    RDLogger.DisableLog("rdApp.*")
    metric_key = lru_cache(None)(key)
    panel, replay, n = PANELS[args.panel]
    manifest = load_json(panel / "blind/blind_manifest.json")
    labels = {row["molecule_id"]: row for row in load_json(panel / "labels.json")}
    if len(labels) != n or manifest["molecules"] != n:
        raise ValueError("Expected the entire frozen panel")
    audit = {}
    directory = ROOT / "research_wide" / args.panel
    directory.mkdir(exist_ok=True)
    selected, expected = mounted_catalogue()

    def pin(relative):
        path = INPUTS / relative
        audit[relative] = check_external(path, relative, selected, expected)
        return path

    targets = query_targets(panel, manifest)
    current_path = INPUTS / f"pubchem_current_{args.panel}.json"
    current = load_json(current_path) if current_path.exists() else None
    stages = replay_stages(replay, labels, manifest, audit)
    if (replay / "pc_lists.json").is_file():
        archived_targets = {qid: float(row["target"]) for qid, row in load_json(replay / "pc_lists.json").items()}
        for qid, target in archived_targets.items():
            if abs(targets[qid] / target - 1) > 0.1e-6:
                raise ValueError(f"Local neutral-mass reconstruction differs for {qid}")
        targets.update(archived_targets)
    if args.refresh_stages:
        previous = load_json(directory / "trace_manifest.json")
        if previous["query_sha"] != manifest["sha256"] or previous["label_sha"] != sha256(panel / "labels.json"):
            raise ValueError("Existing coverage trace belongs to a different evaluation panel")
        audit = {**previous["files"], **audit}
        old = pd.read_csv(directory / "coverage_trace.csv")
        if "output_sha" in previous and previous["output_sha"] != sha256(directory / "coverage_trace.csv"):
            raise ValueError("Existing coverage trace was modified")
        archived = pd.DataFrame({"molecule_id": qid, **coverage_stage_row(row, qid, stages, metric_key)}
                                for qid, row in labels.items())
        frame = old.drop(columns=old.columns.intersection(archived.columns).drop("molecule_id")).merge(
            archived, on="molecule_id", validate="1:1")
    else:
        sources, local = inventories(pin)
        print(f"{args.panel}: loaded {len(sources)} structure tables", file=sys.stderr, flush=True)
        for path in local:
            audit[str(path.relative_to(ROOT))] = {"sha256": sha256(path), "verification": "local_external_snapshot"}
        catalogue = {}
        for name, source in sources.items():
            catalogue[name] = all_matches(source, labels, targets, metric_key)
            print(f"{args.panel}: scanned {name} ({len(source)} rows)", file=sys.stderr, flush=True)
        pc = frozen_pubchem(pin, labels, targets)
        print(f"{args.panel}: checked indexed PubChem rows", file=sys.stderr, flush=True)
        frame = pd.DataFrame(coverage_row(row, qid, stages, catalogue, pc, current, targets.get(qid), metric_key)
                             for qid, row in labels.items()).merge(fetch_simulators(args.panel), left_on="molecule_id", right_index=True, validate="1:1")
    frame.to_csv(directory / "coverage_trace.csv", index=False)
    summary = {"panel": args.panel, "n": len(frame), "query_sha": manifest["sha256"],
               "output_sha": sha256(directory / "coverage_trace.csv"),
               "label_sha": sha256(panel / "labels.json"), "rank_sources": {
                   name: int(frame[f"{name}_rank"].notna().sum()) for name in stages},
               "files": audit, "current_pubchem": None if not current else Counter(frame.pubchem_current_status)}
    if "final_rank" in frame:
        misses = frame.loc[frame.final_rank.isna()]
        misses.to_csv(directory / "final_misses.csv", index=False)
        summary["misses"] = len(misses)
        summary["miss_ranks_by_stage"] = {name: int(misses[f"{name}_rank"].notna().sum()) for name in stages}
        summary["misses_outside_both_simulators"] = int(misses[["simulated_isdb_rank", "simulated_ice_rank"]].isna().all(axis=1).sum())
    (directory / "trace_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()

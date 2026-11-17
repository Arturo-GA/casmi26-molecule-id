"""AC01: metadata-only acquisition census for fixed, already-observed pairs."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "experiments/g0_novelty_20261116"))
from metric_key import metric_key, plain_key
from inventory_sources import windows_cpu_affinity, peak_working_set_bytes
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

MB_REL = ".cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
FORBIDDEN = ("experiments/r21", "experiments/r22", "experiments/r27", "experiments/r32")
READS = set()
START = time.monotonic()
CPU_START = time.process_time()


def path(relative):
    clean = str(relative).replace("\\", "/")
    assert not any(clean.startswith(s) for s in FORBIDDEN), "Protected source rejected"
    p = (ROOT / clean).resolve(strict=True)
    assert p.is_relative_to(ROOT) and p.is_file()
    READS.add(clean)
    return p


def guard():
    if time.process_time() - CPU_START > 1200 or time.monotonic() - START > 1800:
        raise TimeoutError("AC01 budget reached")
    if peak_working_set_bytes() >= 2 * 1024**3:
        raise MemoryError("AC01 memory cap reached")


def read_json(relative):
    return json.loads(path(relative).read_text(encoding="utf-8"))


def csv_rows(relative):
    with path(relative).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=8192)
def structural(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    key = metric_key(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    Chem.RemoveStereochemistry(scaffold)
    return {"key": key, "raw": plain_key(smiles), "formula": rdMolDescriptors.CalcMolFormula(mol),
            "scaffold": Chem.MolToSmiles(scaffold, isomericSmiles=False),
            "charge": Chem.GetFormalCharge(mol), "heavy_atoms": mol.GetNumHeavyAtoms()}


def energy_train(row):
    values = row.get("collision_energy_ev") or []
    try:
        values = [float(x) for x in values]
    except (ValueError, TypeError):
        return "unknown", None
    if len(values) > 1:
        return "stepped_or_multiple", None
    if len(values) == 1 and row.get("collision_energy_orig_units") == "eV" and math.isfinite(values[0]) and values[0] > 0:
        return "single_eV", values[0]
    return "unknown_or_non_eV", None


def energy_massbank(text):
    text = str(text or "").strip()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*eV", text, flags=re.I)
    if match and float(match.group(1)) > 0:
        return "single_eV", float(match.group(1))
    if re.search(r"ramp|step|[-,;/]", text, re.I):
        return "multiple_or_unparsed", None
    return "unknown_or_non_eV", None


def sign(value):
    value = str(value or "").casefold()
    return "positive" if value in ("positive", "+", "pos") else "negative" if value in ("negative", "-", "neg") else "unknown"


def main():
    assert not (HERE / "summary.json").exists(), "Preserve previous outputs"
    assert rdBase.rdkitVersion == "2026.03.3"
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    data_dir = HERE / "data"
    data_dir.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    pairs, structures = [], defaultdict(set)
    r76 = read_json("experiments/r76_v589_case_review/results.json")["cases"]
    r76_map = read_json("experiments/r76_v589_case_review/run/locked_predictions.json")
    for case_id, row in sorted(r76.items()):
        if row["true_key"] == row["leader_key"]:
            continue
        pairs.append({"cohort": "R76_observed", "query": r76_map[case_id]["mid"], "case_id": case_id,
                      "true_key": row["true_key"], "rival_key": row["leader_key"], "query_source": "unknown_in_R76_result",
                      "historical_same_formula": row["formula"] == row["leader_formula"]})
        structures[row["true_key"]].add(row["true_smiles"])
        structures[row["leader_key"]].add(row["leader_smiles"])

    dev_rows = list(csv_rows("experiments/r90_r91_v589_transfer/results/dev_por_consulta.csv"))
    dev_ids = {r["query"] for r in dev_rows}
    declared = {r["query"] for r in csv_rows("experiments/r81_r82_parallel/catalog_by_query.csv")}
    assert dev_ids == declared and len(dev_ids) == 301
    baseline_rel = ".cache/r80_polarity/remote_v1/r80_blind_rankings.csv"
    assert digest(path(baseline_rel)) == read_json("experiments/r80_v589_polarity/headroom.json")["prediction_sha"]
    base = {r["molecule_id"]: r["smiles"].split(";")[0].strip()
            for r in csv_rows(baseline_rel) if r["molecule_id"] in dev_ids}
    assert set(base) == dev_ids
    for row in dev_rows:
        smi = base[row["query"]]
        props = structural(smi)
        assert props and props["key"]
        if props["key"] == row["key"]:
            continue
        pairs.append({"cohort": "R80_R91_development301", "query": row["query"], "case_id": row["query"],
                      "true_key": row["key"], "rival_key": props["key"], "query_source": row["source"],
                      "historical_same_formula": None})
        structures[props["key"]].add(smi)
    r94 = read_json("experiments/r94_external_promotions/results/isomer_errors.json")["open_independent_cases"]
    assert len(r94) == 6
    for row in r94:
        pairs.append({"cohort": "R94_observed_" + row["panel"], "query": row["query"], "case_id": row["query"],
                      "true_key": row["true_key"], "rival_key": row["candidate"], "query_source": row["source"],
                      "historical_same_formula": row["same_formula"]})
    targets = {r[k] for r in pairs for k in ("true_key", "rival_key")}
    initial_pairs = len(pairs)
    target_array = pa.array(sorted(targets))
    catalogue_receipts = []
    for relative, key_col, smi_col in (
        (".cache/r90_transfer/dev_pool.parquet", "key", "smiles"),
        ("experiments/r35_open_retrieval/catalogue/representations.parquet", "key", "smiles"),
        (".cache/r79_v589_core_v1/pool_meta.parquet", "key", "smiles"),
    ):
        p = path(relative)
        frame = pq.read_table(p, columns=[key_col, smi_col], filters=[(key_col, "in", sorted(targets))], use_threads=False)
        accepted, mismatch = 0, 0
        for row in frame.to_pylist():
            guard()
            props = structural(row[smi_col])
            if props and props["key"] == row[key_col]:
                structures[row[key_col]].add(row[smi_col]); accepted += 1
            else:
                mismatch += 1
        catalogue_receipts.append({"path": relative, "target_rows": len(frame), "direct_metric_verified_rows": accepted,
                                   "historical_key_disagreements": mismatch})
    # Raw source keys are also probes only; every selected structure is checked directly.
    raw_to_keys = defaultdict(set)
    for key in targets:
        raw_to_keys[key].add(key)
        for smi in list(structures[key]):
            props = structural(smi)
            if props and props["key"] == key:
                raw_to_keys[props["raw"]].add(key)
            else:
                structures[key].discard(smi)
    raw_values = pa.array(sorted(k for k in raw_to_keys if k))
    known_source_rows = set()
    for q, indices in read_json(".cache/r80_polarity/query_rows.json").items():
        if q in dev_ids:
            known_source_rows.update(indices)
    r94_indices = read_json(".cache/r94_external/reserve_indices.json")
    selected_qids = {r["query"] for r in pairs}
    if isinstance(r94_indices, dict):
        for q, indices in r94_indices.items():
            if q in selected_qids and isinstance(indices, list):
                known_source_rows.update(int(i) for i in indices)

    refs, schema_receipts, alias_disagreements = [], [], Counter()
    train_cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib", "instrument_type", "adduct",
                  "ionization_mode", "precursor_mz", "collision_energy_ev", "collision_energy_orig",
                  "collision_energy_orig_units", "num_peaks", "base_peak_intensity"]
    mb_cols = ["spectrum_id", "source", "source_institution", "smiles", "inchikey", "formula", "precursor_mz", "adduct",
               "ion_mode", "ms_type", "instrument_type", "collision_energy", "num_peaks", "is_casmi_subset", "license"]
    for corpus, relative, columns in (("train_public", "data/train.parquet", train_cols), ("massbank_harmonized", MB_REL, mb_cols)):
        p = path(relative); before = (p.stat().st_size, p.stat().st_mtime_ns)
        pf = pq.ParquetFile(p)
        schema_receipts.append({"corpus": corpus, "path": relative, "bytes": before[0], "mtime_ns": before[1],
                                "footer_rows": pf.metadata.num_rows,
                                "columns_read": columns, "schema": str(pf.schema_arrow),
                                "peak_columns_read": False, "current_Bstar_version_equivalence": "unknown"})
        offset = 0
        for batch in pf.iter_batches(batch_size=32768, columns=columns, use_threads=False):
            guard()
            table = pa.Table.from_batches([batch])
            raw = table["inchikey14"] if corpus == "train_public" else pc.utf8_slice_codeunits(table["inchikey"], 0, 14)
            keep = pc.is_in(raw, value_set=raw_values)
            indices = pc.indices_nonzero(keep).to_pylist()
            chosen = table.filter(keep).to_pylist()
            for local_row, row in zip(indices, chosen):
                smi = row["normalized_smiles"] if corpus == "train_public" else row["smiles"]
                if not smi:
                    continue
                props = structural(smi)
                if not props or props["key"] not in targets:
                    alias_disagreements[corpus] += 1
                    continue
                key = props["key"]
                structures[key].add(smi)
                if corpus == "massbank_harmonized" and (row["ms_type"] != "MS2" or row["is_casmi_subset"]):
                    continue
                energy_kind, ev = energy_train(row) if corpus == "train_public" else energy_massbank(row["collision_energy"])
                source = row["ingest_lib"] if corpus == "train_public" else (row["source_institution"] or "unknown")
                rec_id = f"train:{offset+local_row}" if corpus == "train_public" else str(row["spectrum_id"])
                refs.append({"key": key, "raw_key14": props["raw"], "formula": props["formula"], "corpus": corpus,
                             "record_id": rec_id, "source_row": offset+local_row, "source": source,
                             "instrument": row["instrument_type"] or "unknown", "adduct": row["adduct"] or "unknown",
                             "polarity": sign(row["ionization_mode"] if corpus == "train_public" else row["ion_mode"]),
                             "energy_kind": energy_kind, "energy_eV": ev,
                             "energy_original": str(row["collision_energy_orig"] if corpus == "train_public" else row["collision_energy"]),
                             "precursor_mz": row["precursor_mz"], "num_peaks": row["num_peaks"],
                             "bpi_available": row.get("base_peak_intensity") is not None and math.isfinite(float(row.get("base_peak_intensity", float("nan")))),
                             "query_source_record": corpus == "train_public" and offset+local_row in known_source_rows,
                             "license": row.get("license")})
            offset += len(batch)
        assert offset == pf.metadata.num_rows and before == (p.stat().st_size, p.stat().st_mtime_ns)
        print(json.dumps({"corpus": corpus, "selected_metadata_records": sum(r["corpus"] == corpus for r in refs)}), flush=True)

    query_meta = defaultdict(list)
    query_paths = [
        ("R76", "experiments/r74_v589_amine_transfer/run/input/mass-spectra/test.parquet"),
        ("R80", ".cache/r90_transfer/dev_queries.parquet"),
        ("R94", ".cache/r94_external/queries.parquet"),
    ]
    query_columns = ["molecule_id", "spectrum_id", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
                     "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units", "base_peak_intensity"]
    r91_pin = read_json("experiments/r90_r91_v589_transfer/results/r91_inputs.json")
    assert digest(path(".cache/r90_transfer/dev_queries.parquet")) == r91_pin["queries"]
    assert digest(path(".cache/r90_transfer/dev_pool.parquet")) == r91_pin["evidence"]
    for cohort, relative in query_paths:
        p = path(relative)
        tab = pq.read_table(p, columns=query_columns, filters=[("molecule_id", "in", sorted(selected_qids))], use_threads=False)
        for row in tab.to_pylist():
            if cohort == "R80":
                assert row["molecule_id"] in dev_ids
            kind, ev = energy_train(row)
            query_meta[row["molecule_id"]].append({"record_id": row["spectrum_id"], "adduct": row["adduct"],
                "polarity": sign(row["ionization_mode"]), "instrument": row["instrument_type"],
                "energy_kind": kind, "energy_eV": ev, "precursor_mz": row["precursor_mz"], "metadata_origin": relative})
    replica = pq.read_table(path(".cache/r94_external/replica_queries.parquet"), columns=["query", "spectrum_id", "adduct", "precursor_mz"],
                            filters=[("query", "in", sorted(selected_qids))], use_threads=False).to_pylist()
    ref_by_id = {r["record_id"]: r for r in refs if r["corpus"] == "massbank_harmonized"}
    replica_ids = {r["spectrum_id"] for r in replica}
    for row in refs:
        if row["corpus"] == "massbank_harmonized" and row["record_id"] in replica_ids:
            row["query_source_record"] = True
    for row in replica:
        original = ref_by_id.get(row["spectrum_id"])
        if original:
            query_meta[row["query"]].append({k: original[k] for k in
                ("record_id", "adduct", "polarity", "instrument", "energy_kind", "energy_eV", "precursor_mz")})

    def groups(rows):
        out = defaultdict(set)
        for row in rows:
            if row["energy_kind"] == "single_eV" and row["source"] != "unknown":
                out[(row["corpus"], row["source"], row["instrument"], row["adduct"], row["polarity"])].add(row["energy_eV"])
        return out

    def ionic_pairs(rows):
        by_condition = defaultdict(set)
        for row in rows:
            if row["energy_kind"] == "single_eV" and row["source"] != "unknown":
                by_condition[(row["corpus"], row["source"], row["instrument"], row["energy_eV"])].add((row["adduct"], row["polarity"]))
        return by_condition

    by_key = defaultdict(list)
    for ref in refs:
        by_key[ref["key"]].append(ref)
    for pair in pairs:
        guard()
        tp, rp = pair["true_key"], pair["rival_key"]
        reps = {}
        for key in (tp, rp):
            valid = [s for s in structures[key] if structural(s) and structural(s)["key"] == key]
            reps[key] = structural(min(valid, key=lambda s: hashlib.sha256(s.encode()).hexdigest())) if valid else None
        a, b = reps[tp], reps[rp]
        pair["formula_verified_equal"] = bool(a and b and a["formula"] == b["formula"] and a["charge"] == b["charge"])
        pair["formula"] = a["formula"] if pair["formula_verified_equal"] else None
        pair["structure_resolved"] = bool(a and b)
        pair["same_nonempty_murcko_screen"] = bool(a and b and a["scaffold"] and a["scaffold"] == b["scaffold"])
        pair["regioisomer_relation_certified"] = False
        pair["reference_counts"] = {"truth": len(by_key[tp]), "rival": len(by_key[rp])}
        pair["reference_ce3_matches"] = []
        pair["reference_ce3_record_disjoint_matches"] = []
        pair["cross_ion_matches"] = []
        pair["cross_ion_record_disjoint_matches"] = []
        for disjoint in (False, True):
            left = [r for r in by_key[tp] if not disjoint or not r["query_source_record"]]
            right = [r for r in by_key[rp] if not disjoint or not r["query_source_record"]]
            ga, gb = groups(left), groups(right)
            dest = "reference_ce3_record_disjoint_matches" if disjoint else "reference_ce3_matches"
            for group in sorted(set(ga) & set(gb)):
                common = sorted(ga[group] & gb[group])
                if len(common) >= 3:
                    pair[dest].append({"condition": list(group), "common_simple_eV": common})
            ia, ib = ionic_pairs(left), ionic_pairs(right)
            dest = "cross_ion_record_disjoint_matches" if disjoint else "cross_ion_matches"
            for group in sorted(set(ia) & set(ib)):
                common = ia[group] & ib[group]
                if len(common) >= 2:
                    pair[dest].append({"condition": list(group), "shared_ions": sorted([list(v) for v in common]),
                                       "protonated_deprotonated": {("[M+H]+", "positive"), ("[M-H]-", "negative")} <= common})
        qrows = query_meta[pair["query"]]
        qgroups = defaultdict(set)
        for r in qrows:
            if r["energy_kind"] == "single_eV":
                qgroups[(r["instrument"], r["adduct"], r["polarity"])].add(r["energy_eV"])
        pair["query_records"] = len(qrows)
        pair["query_simple_energy_groups"] = [{"condition": list(g), "energies_eV": sorted(v)} for g, v in sorted(qgroups.items())]
        pair["query_ce3"] = any(len(v) >= 3 for v in qgroups.values())
        pair["query_multiple_ions"] = len({(r["adduct"], r["polarity"]) for r in qrows}) >= 2
        pair["query_reference_ce3_same_metadata"] = []
        for ref_group in pair["reference_ce3_matches"]:
            corpus, source, instrument, adduct, polarity = ref_group["condition"]
            if corpus == "train_public" and source == pair["query_source"]:
                common = sorted(set(ref_group["common_simple_eV"]) & qgroups.get((instrument, adduct, polarity), set()))
                if len(common) >= 3:
                    pair["query_reference_ce3_same_metadata"].append({"condition": ref_group["condition"], "common_simple_eV": common})
        pair["experimental_independence_certified"] = False
        pair["self_reference_exclusion_limit"] = "R80/R94 known source records excluded; R76 source row mapping and cross-file spectral duplicates not certified"
    assert len(pairs) == initial_pairs
    pq.write_table(pa.Table.from_pylist(refs), data_dir / "reference_metadata.parquet", compression="zstd")
    (data_dir / "pairs.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir / "query_metadata.json").write_text(json.dumps(dict(query_meta), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    known = [p for p in pairs if p["formula_verified_equal"]]
    def counts(collection):
        return {"pairs": len(collection), "queries": len({p["query"] for p in collection}),
                "query_ce3": sum(p["query_ce3"] for p in collection),
                "query_multiple_ions": sum(p["query_multiple_ions"] for p in collection),
                "both_reference_ce3": sum(bool(p["reference_ce3_matches"]) for p in collection),
                "both_reference_ce3_record_disjoint": sum(bool(p["reference_ce3_record_disjoint_matches"]) for p in collection),
                "query_and_reference_ce3_same_metadata": sum(bool(p["query_reference_ce3_same_metadata"]) for p in collection),
                "both_reference_cross_ion": sum(bool(p["cross_ion_matches"]) for p in collection),
                "both_reference_cross_ion_record_disjoint": sum(bool(p["cross_ion_record_disjoint_matches"]) for p in collection),
                "same_nonempty_murcko_screen": sum(p["same_nonempty_murcko_screen"] for p in collection)}
    source_pins = {}
    for relative in sorted(READS | {str((HERE / "PROTOCOL.txt").relative_to(ROOT)).replace("\\", "/"), str(Path(__file__).relative_to(ROOT)).replace("\\", "/")}):
        p = ROOT / relative
        source_pins[relative] = {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                                 "sha256": digest(p) if p.stat().st_size < 16 * 1024**2 else None}
    summary = {
        "status": "completed_metadata_census_no_separability_test", "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "rdkit": rdBase.rdkitVersion,
        "all_pairs": counts(pairs), "equal_formula_verified": counts(known),
        "equal_formula_by_cohort": {c: counts([p for p in known if p["cohort"] == c]) for c in sorted({p["cohort"] for p in pairs})},
        "targets": len(targets), "targets_with_verified_structure": sum(bool(structures[k]) for k in targets),
        "metadata_reference_records": len(refs), "reference_records_by_corpus": dict(Counter(r["corpus"] for r in refs)),
        "energy_categories": dict(Counter(r["corpus"] + "|" + r["energy_kind"] for r in refs)),
        "catalogue_alias_resolution": catalogue_receipts, "selected_raw_probe_metric_disagreements": dict(alias_disagreements),
        "source_schemas": schema_receipts, "source_pins": source_pins,
        "scope": {"new_labels_accessed": False, "reserved_files_accessed": False, "model_weights_accessed": False,
                  "peak_arrays_read": False, "new_query_panel_selected": False, "training": False,
                  "R80_query_population": "301 previously observed development IDs only", "historical_other199_used_as_queries": False},
        "limits": {"independent_acquisition_pairs_certified": 0, "regioisomer_pairs_certified": 0,
                   "ceiling_measured": False, "Bstar_improvement_measured": False,
                   "reference_absence_is_exhaustive": False,
                   "record_disjoint_is_not_independent": True,
                   "alias_resolution": "Known published representations and direct metric check; not an exhaustive tautomer/alias closure",
                   "reference_comparability": "Same corpus/source or institution/instrument-type/adduct/polarity and explicit simple eV; actual device/run metadata unavailable"},
        "resources": {"cpu_seconds": time.process_time() - CPU_START, "wall_seconds": time.monotonic() - START,
                      "peak_working_set_bytes": peak_working_set_bytes(), "affinity": affinity, "gpu_hours": 0, "rental_usd": 0,
                      "new_data_bytes": sum(p.stat().st_size for p in data_dir.iterdir())},
    }
    guard()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "all_pairs": summary["all_pairs"], "equal_formula": summary["equal_formula_verified"],
                      "metadata_records": len(refs), "resources": summary["resources"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failed = HERE / "INCOMPLETE.json"
        if not failed.exists():
            failed.write_text(json.dumps({"error": type(exc).__name__ + ": " + str(exc),
                                         "cpu_seconds": time.process_time() - CPU_START,
                                         "wall_seconds": time.monotonic() - START}, indent=2) + "\n", encoding="utf-8")
        raise

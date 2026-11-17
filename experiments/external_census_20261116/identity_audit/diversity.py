"""Describe curator-only diversity after the completed three-source raw filter."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/g0_novelty_20261116"))
from inventory_sources import windows_cpu_affinity, peak_working_set_bytes
import pyarrow.parquet as pq
import pyarrow as pa
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

IDENTITIES = HERE / "data/identity_records.parquet"
MEMBERSHIP = ROOT / "data/external/pubchem_membership_20261116/target_membership_all_raw_sources.parquet"
MEMBERSHIP_SUMMARY = ROOT / "experiments/pubchem_membership_20261116/supplement_summary.json"
OUT = HERE / "diversity_summary.json"
RESULT = HERE / "DIVERSITY_RESULTS.txt"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start, cpu_start = time.monotonic(), time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    if OUT.exists() or RESULT.exists():
        raise FileExistsError("This audit preserves existing outputs")
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    assert rdBase.rdkitVersion == "2026.03.3"
    complete = json.loads(MEMBERSHIP_SUMMARY.read_text(encoding="utf-8"))
    assert complete["status"] == "complete_three_sources_two_keys_partial_filter"
    membership = pq.read_table(MEMBERSHIP, use_threads=False).to_pylist()
    rows = pq.read_table(IDENTITIES, use_threads=False).to_pylist()
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["raw_key14"]].append(row)
    assert len(membership) == len(by_key) == complete["target_identities"] == 112
    assert {r["raw_key14"] for r in membership} == set(by_key)
    for row in membership:
        metrics = {r["local_metric_key14"] for r in by_key[row["raw_key14"]]}
        assert len(metrics) == 1 and metrics == {row["local_metric_key14"]}, "Unclosed metric aliases"
        assert row["all_three_any_present"] == any(row[c] for c in (
            "raw_in_pubchem_v13", "local_metric_in_pubchem_raw_v13", "delta_raw_present",
            "delta_metric_present", "growth_raw_present", "growth_metric_present"))
    surviving = {r["raw_key14"] for r in membership if not r["all_three_any_present"]}
    assert len(surviving) == complete["all_sources"]["absent_both_keys_all_three"]
    amide = Chem.MolFromSmarts("[CX3](=[OX1])[N]")
    descriptors, scaffold_counts, element_presence, element_totals = [], Counter(), Counter(), Counter()
    groups = {name: Counter() for name in ("source", "license", "adduct", "ion_mode", "instrument_type")}

    def guard():
        if time.monotonic() - start > 60:
            raise TimeoutError("60-second cap reached")
        if peak_working_set_bytes() >= 2 * 1024**3:
            raise MemoryError("2-GiB cap reached")

    for key in sorted(surviving):
        guard()
        exact_rows = by_key[key]
        row = min(exact_rows, key=lambda r: r["exact_smiles_sha256"])
        mol = Chem.MolFromSmiles(row["smiles"])
        assert mol is not None
        elements = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
        rings = rdMolDescriptors.CalcNumRings(mol)
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        Chem.RemoveStereochemistry(scaffold)
        scaffold_text = Chem.MolToSmiles(scaffold, isomericSmiles=False)
        if scaffold_text:
            scaffold_counts[scaffold_text] += 1
        element_presence.update(elements.keys())
        element_totals.update(elements)
        descriptors.append({
            "exact_mass": rdMolDescriptors.CalcExactMolWt(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(), "rings": rings,
            "acyclic": rings == 0, "empty_murcko": not bool(scaffold_text),
            "components": len(Chem.GetMolFrags(mol)),
            "fluorine_ge4": elements.get("F", 0) >= 4,
            "amide_edges_ge2": len(mol.GetSubstructMatches(amide, uniquify=True)) >= 2,
            "any_aromatic_atom": any(atom.GetIsAromatic() for atom in mol.GetAtoms()),
        })
        for column in groups:
            groups[column].update({str(r.get(column) or "missing") for r in exact_rows})

    def ranges(column):
        values = [r[column] for r in descriptors]
        return {"min": min(values) if values else None, "median": statistics.median(values) if values else None,
                "max": max(values) if values else None}

    features = {name: sum(r[name] for r in descriptors) for name in
                ("fluorine_ge4", "amide_edges_ge2", "any_aromatic_atom")}
    original_survivor_records = sum(len(by_key[k]) for k in surviving)
    inputs = [IDENTITIES, MEMBERSHIP, MEMBERSHIP_SUMMARY, HERE / "DIVERSITY_PROTOCOL.txt", Path(__file__)]
    summary = {
        "status": "completed_curator_diversity_after_three_source_raw_filter",
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": {"original_raw_identities": len(by_key), "identities_excluded_by_any_key_match": 112 - len(surviving),
                   "surviving_raw_identities": len(surviving), "surviving_records": original_survivor_records,
                   "unique_local_metric_keys": len({r["local_metric_key14"] for k in surviving for r in by_key[k]}),
                   "unit": "published raw identity; deterministic minimum exact-SMILES SHA256 representative",
                   "metric_alias_sets_checked": 112, "metric_alias_disagreements": 0,
                   "filter": "union of raw and local metric target token membership in PubChem v13 main, delta, growth raw indices"},
        "descriptor_ranges": {name: ranges(name) for name in ("exact_mass", "heavy_atoms", "rings", "components")},
        "rings_histogram": dict(sorted(Counter(r["rings"] for r in descriptors).items())),
        "elements": {"identities_containing_explicit_atom": dict(sorted(element_presence.items())),
                     "explicit_atom_totals": dict(sorted(element_totals.items())),
                     "note": "Implicit hydrogens are not enumerated by this count"},
        "scaffolds": {"unique_nonempty_murcko": len(scaffold_counts),
                      "nonempty_scaffold_group_sizes_descending": sorted(scaffold_counts.values(), reverse=True),
                      "acyclic_identities": sum(r["acyclic"] for r in descriptors),
                      "empty_murcko_identities": sum(r["empty_murcko"] for r in descriptors),
                      "disconnected_identities": sum(r["components"] > 1 for r in descriptors)},
        "overlapping_structural_features": features,
        "feature_intersections": {"fluorine_ge4_and_amide_edges_ge2": sum(r["fluorine_ge4"] and r["amide_edges_ge2"] for r in descriptors),
                                  "fluorine_ge4_and_aromatic": sum(r["fluorine_ge4"] and r["any_aromatic_atom"] for r in descriptors),
                                  "amide_edges_ge2_and_aromatic": sum(r["amide_edges_ge2"] and r["any_aromatic_atom"] for r in descriptors)},
        "identity_counts_by_metadata_value": {name: dict(sorted(values.items())) for name, values in groups.items()},
        "contract": {"rdkit": rdBase.rdkitVersion, "amide_smarts": "[CX3](=[OX1])[N]",
                     "implicit_normalization": False, "stereochemistry_in_murcko_grouping": False,
                     "scaffold_values_or_identity_keys_in_output": False,
                     "structural_features_are_certified_chemical_classes": False},
        "interpretation": {"G0_passed": False, "natural_C_T_L_eligible_count": None,
                           "evaluation_panel_created": False, "model_scores_used": False,
                           "protected_reserves_accessed": False,
                           "claim": "Descriptive diversity of unresolved candidates only; partial raw-index absence never certifies C/T/L",
                           "scope_limit": "No full canonical universe closure, spectral quality assessment, or representative-domain claim"},
        "pins": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in inputs},
        "resources": {"elapsed_seconds": time.monotonic() - start, "process_cpu_seconds": time.process_time() - cpu_start,
                      "peak_working_set_bytes": peak_working_set_bytes(), "affinity": affinity,
                      "max_seconds": 60, "gpu_hours": 0, "rental_usd": 0},
    }
    guard()
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["G0-B2 — Diversidad curatoria descriptiva, sin panel; G0 NO SUPERADO", "",
             f"Supervivientes del filtro conjunto main/delta/growth y claves RAW/métrica: {len(surviving)} de112 identidades; {original_survivor_records} registros.",
             "La exclusión es conservadora; la ausencia restante no certifica C/T/L ni novedad de estructura.",
             f"Rangos (min/mediana/max): {summary['descriptor_ranges']}.",
             f"Esqueletos Murcko no vacíos distintos: {len(scaffold_counts)}; tamaños de grupos: {summary['scaffolds']['nonempty_scaffold_group_sizes_descending']}.",
             f"Acíclicas: {summary['scaffolds']['acyclic_identities']}; esqueletos vacíos: {summary['scaffolds']['empty_murcko_identities']}; multicomponente: {summary['scaffolds']['disconnected_identities']}.",
             f"Rasgos solapados (NO clases químicas certificadas): {features}.",
             f"Presencia de elementos explícitos: {dict(sorted(element_presence.items()))}.",
             f"Fuentes por identidad: {summary['identity_counts_by_metadata_value']['source']}.",
             f"Licencias por identidad: {summary['identity_counts_by_metadata_value']['license']}.", "",
             "No se usaron predicciones, fingerprints, GPU o reservas; no se creó panel.",
             "Un esqueleto distinto no garantiza diversidad funcional/espectral ni representatividad del test.",
             "El siguiente paso depende de cerrar catálogos y exclusiones; estos descriptores sólo informan viabilidad.",
             f"Recursos: {summary['resources']['elapsed_seconds']:.3f}s wall, {summary['resources']['process_cpu_seconds']:.3f}s CPU, "
             f"pico {summary['resources']['peak_working_set_bytes']/1024**2:.2f}MiB; CPU1,0GPU,0USD."]
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({name: summary[name] for name in ("cohort", "descriptor_ranges", "scaffolds", "overlapping_structural_features", "resources")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

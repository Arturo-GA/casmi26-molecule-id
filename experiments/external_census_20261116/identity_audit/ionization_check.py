"""Append-only charge/fragment audit of the 21 unresolved public identities."""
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
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start, cpu_start = time.monotonic(), time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    out, result = HERE / "IONIZATION_CHECK.json", HERE / "IONIZATION_CHECK.txt"
    assert not out.exists() and not result.exists(), "Do not overwrite prior evidence"
    affinity = windows_cpu_affinity()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    assert rdBase.rdkitVersion == "2026.03.3"
    diversity_path = HERE / "diversity_summary.json"
    diversity = json.loads(diversity_path.read_text(encoding="utf-8"))
    for relative, pin in diversity["pins"].items():
        assert digest(ROOT / relative) == pin["sha256"], "Diversity inputs/code changed"
    identities = HERE / "data/identity_records.parquet"
    membership_path = ROOT / "data/external/pubchem_membership_20261116/target_membership_all_raw_sources.parquet"
    membership = pq.read_table(membership_path, use_threads=False).to_pylist()
    selected = {r["raw_key14"] for r in membership if not r["all_three_any_present"]}
    assert len(selected) == diversity["cohort"]["surviving_raw_identities"] == 21
    by_key = defaultdict(dict)
    for row in pq.read_table(identities, use_threads=False).to_pylist():
        if row["raw_key14"] in selected:
            by_key[row["raw_key14"]][row["exact_smiles_sha256"]] = row["smiles"]
    records, variants = [], Counter()
    for key in sorted(selected):
        if time.monotonic() - start > 30 or peak_working_set_bytes() > 2 * 1024**3:
            raise RuntimeError("Resource cap reached")
        local = []
        for text_hash, smiles in sorted(by_key[key].items()):
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None
            charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]
            local.append({"net_formal_charge": Chem.GetFormalCharge(mol),
                          "positive_atoms": sum(q > 0 for q in charges),
                          "negative_atoms": sum(q < 0 for q in charges),
                          "components": len(Chem.GetMolFrags(mol)),
                          "dot_in_smiles": "." in smiles,
                          "heavy_atoms": mol.GetNumHeavyAtoms(),
                          "explicit_hydrogen_atoms": sum(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()),
                          "exact_mass": rdMolDescriptors.CalcExactMolWt(mol),
                          "rings": rdMolDescriptors.CalcNumRings(mol)})
        records.append(local[0])  # Same minimum exact-SMILES SHA256 rule as diversity.py.
        for name in ("net_formal_charge", "positive_atoms", "negative_atoms", "components", "dot_in_smiles", "heavy_atoms"):
            variants[name + "_varies_between_exact_smiles"] += len({r[name] for r in local}) > 1

    def span(name):
        values = [r[name] for r in records]
        return {"min": min(values), "median": statistics.median(values), "max": max(values)}

    counts = {
        "net_positive": sum(r["net_formal_charge"] > 0 for r in records),
        "net_negative": sum(r["net_formal_charge"] < 0 for r in records),
        "net_zero": sum(r["net_formal_charge"] == 0 for r in records),
        "net_zero_with_positive_and_negative_atoms": sum(r["net_formal_charge"] == 0 and r["positive_atoms"] > 0 and r["negative_atoms"] > 0 for r in records),
        "any_formally_charged_atom": sum(r["positive_atoms"] + r["negative_atoms"] > 0 for r in records),
        "multiple_components": sum(r["components"] > 1 for r in records),
        "smiles_contains_dot": sum(r["dot_in_smiles"] for r in records),
        "mass_below_157_Da": sum(r["exact_mass"] < 157 for r in records),
        "mass_above_1159_Da": sum(r["exact_mass"] > 1159 for r in records),
    }
    manifest_path = ROOT / "data/external/pubchem_membership_20261116/MANIFEST_ANNOTATIONS.json"
    dataset_path = ROOT / "experiments/pubchem_membership_20261116/dataset_metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pins = [identities, membership_path, diversity_path, HERE / "diversity.py", manifest_path,
            dataset_path, HERE / "IONIZATION_PROTOCOL.txt", Path(__file__)]
    summary = {
        "status": "complete_charge_fragment_interpretation_check", "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "identities": 21,
        "counts": counts,
        "net_formal_charge_histogram": dict(sorted(Counter(r["net_formal_charge"] for r in records).items())),
        "component_histogram": dict(sorted(Counter(r["components"] for r in records).items())),
        "ranges": {name: span(name) for name in ("heavy_atoms", "positive_atoms", "negative_atoms", "exact_mass", "explicit_hydrogen_atoms")},
        "charge_by_ring_presence": {kind: dict(sorted(Counter(r["net_formal_charge"] for r in records if (r["rings"] == 0) == acyclic).items()))
                                    for kind, acyclic in (("acyclic", True), ("cyclic", False))},
        "within_identity_exact_smiles_variant_findings": dict(variants),
        "catalogue_metadata_scope": {
            "requested_dataset_version": dataset["requested_version"],
            "annotation_manifest_internal_version": manifest["version"],
            "annotation_manifest_pubchem_release": manifest["pubchem_release"],
            "tier_row_count_declared": manifest["tier"]["tier_rows"],
            "filters_found": "Dataset v4 notes explicitly say delta structures pass tier filters within157-1159Da; v9 notes growth passing tier rules",
            "full_tier_filter_specification_observed": False,
            "neutrality_or_component_filters_observed": False,
            "global_pubchem_completeness_established": False,
            "mass_cutoff_use": "Context from delta release notes only, not proof of the cause of any individual absence"},
        "interpretation": {"G0_passed": False, "natural_C_T_L_eligible_count": None,
                           "evaluation_panel_created": False, "structure_modifications_performed": False,
                           "protected_reserves_accessed": False,
                           "causal_explanation_established": False,
                           "claim": "Descriptive flags only. Net charge/components/size may motivate checking catalogue inclusion rules; no inferred novelty or causal explanation"},
        "rdkit": rdBase.rdkitVersion,
        "pins": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in pins},
        "resources": {"elapsed_seconds": time.monotonic() - start, "process_cpu_seconds": time.process_time() - cpu_start,
                      "peak_working_set_bytes": peak_working_set_bytes(), "affinity": affinity,
                      "max_seconds": 30, "gpu_hours": 0, "rental_usd": 0},
    }
    assert summary["resources"]["elapsed_seconds"] <= 30
    assert summary["resources"]["peak_working_set_bytes"] < 2 * 1024**3
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["G0-B3 — Comprobación de carga/fragmentos; no acredita novedad", "",
             "Mismos21 supervivientes del filtro público parcial; no se cambió su estructura.",
             f"Conteos: {counts}.",
             f"Histograma de carga formal neta: {summary['net_formal_charge_histogram']}.",
             f"Componentes: {summary['component_histogram']}.",
             f"Rangos min/mediana/max: {summary['ranges']}.",
             f"Variación entre SMILES exactos de la misma identidad: {dict(variants)}.", "",
             "El manifiesto describe un tier de105875489filas, no todo PubChem global.",
             "Notas de versión del delta: estructuras que pasan filtros del tier en157-1159Da.",
             "No se leyó especificación completa de filtros; neutralidad/componentes quedan desconocidos.",
             "Carga, tamaño o fragmentación observados no prueban por qué falta una clave del catálogo.",
             "No neutralizar ni cambiar sales automáticamente para resolver la ausencia: requiere otro contrato de identidad.",
             "Sin panel, reservas, modelos, red o GPU. Archivos previos intactos y hashes comprobados.",
             f"Recursos: {summary['resources']['elapsed_seconds']:.3f}s wall;{summary['resources']['process_cpu_seconds']:.3f}s CPU;"
             f"{summary['resources']['peak_working_set_bytes']/1024**2:.2f}MiB;CPU1;0USD."]
    result.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({name: summary[name] for name in ("counts", "net_formal_charge_histogram", "component_histogram", "ranges", "within_identity_exact_smiles_variant_findings", "resources")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

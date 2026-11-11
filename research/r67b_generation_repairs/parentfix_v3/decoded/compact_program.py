#!/usr/bin/env python3
"""Score a compact live parent-candidate union with frozen CASMI models.

This program is intended for the competition rerun only.  It accepts candidate
lists produced earlier in the same notebook and never accepts released-query
scores, formula tables, embeddings, or predictions.  There is intentionally no
internal wall-clock deadline.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors


EXPECTED_MANIFEST_SHA256 = "236962c204b52ab060a05b6b78e3b2f0758566ab314c1f0e32e88fb647cfe1e6"
EXPECTED_C02_CHECKPOINT_SHA256 = "49085454156132f93799a580ef7786b73242ddc9df434124d1f53deab3bc6c7c"
EXPECTED_V4_CHECKPOINT_SHA256 = "698114c3e4803ff113e49d267c3da340557290d8c26b63cb630d927ecfa028c4"
EXPECTED_DREAMS_STATE_SHA256 = "d0cf4c15153ac4e1ce6b3b997872994a8a397945b8853921b85621a5ce18b59d"
EXPECTED_FIDDLE_FORMULA_SHA256 = "3a9e9c52fb8f37245ca97b2d404f42b45c39337ed30d0f54f43c3f835cd8fa87"
EXPECTED_FIDDLE_RESCORE_SHA256 = "a7708f98a1564133dc517baf10a20e8eb18ddb2e454f3ea40b463e9a1083c37b"
FIDDLE_DEPENDENCIES = {
    "pyteomics-4.7.5-py3-none-any.whl": "5155e1d2581845926e49b0abd0be8cfd6ea45ffd3511958b805347037c5934c8",
    "molmass-2025.4.14-py3-none-any.whl": "810ef2ec19b2206691e94f52f60e583698e41b00ccbf28b88c62a72f6cd832ed",
    "tqdm-4.70.0-py3-none-any.whl": "7f585706bfddbdebf89daac705b2dfcc16890130727d3197ca62c732b4310953",
}

# The parent emits a one-candidate carrier for molecules it did not process in
# the visible smoke run.  Those rows must remain byte-for-byte on the parent
# ranking; they are not valid inputs to the multi-candidate evidence scorer.
MIN_CANDIDATE_UNION_IDENTITIES = 25

_PARENT_MASS = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "Na": 22.9897692809,
    "K": 38.96370668,
}
_PARENT_ELECTRON = 0.00054857990
_PARENT_PROTON = _PARENT_MASS["H"] - _PARENT_ELECTRON
_PARENT_H2O = 2 * _PARENT_MASS["H"] + _PARENT_MASS["O"]
_PARENT_NH4 = _PARENT_MASS["N"] + 4 * _PARENT_MASS["H"]
_PARENT_FORMATE = (
    _PARENT_MASS["C"] + 2 * _PARENT_MASS["H"] + 2 * _PARENT_MASS["O"]
)
_PARENT_ACETATE = (
    2 * _PARENT_MASS["C"] + 4 * _PARENT_MASS["H"] + 2 * _PARENT_MASS["O"]
)


def _neutral_affine(n_molecules: int, charge: int, delta: float) -> tuple[float, float]:
    return charge / n_molecules, -delta / n_molecules


MASS_ADJUSTMENTS = {
    "[M+H]+": _neutral_affine(1, 1, _PARENT_PROTON),
    "[M+NH4]+": _neutral_affine(1, 1, _PARENT_NH4 - _PARENT_ELECTRON),
    "[M+Na]+": _neutral_affine(1, 1, _PARENT_MASS["Na"] - _PARENT_ELECTRON),
    "[M+K]+": _neutral_affine(1, 1, _PARENT_MASS["K"] - _PARENT_ELECTRON),
    "[M-H2O+H]+": _neutral_affine(1, 1, _PARENT_PROTON - _PARENT_H2O),
    "[M-2H2O+H]+": _neutral_affine(1, 1, _PARENT_PROTON - 2 * _PARENT_H2O),
    "[M+2H]2+": _neutral_affine(1, 2, 2 * _PARENT_PROTON),
    "[M]+": _neutral_affine(1, 1, -_PARENT_ELECTRON),
    "[M-H2O]+": _neutral_affine(1, 1, -_PARENT_ELECTRON - _PARENT_H2O),
    "[M+CH3OH+H]+": _neutral_affine(
        1,
        1,
        _PARENT_PROTON
        + _PARENT_MASS["C"]
        + 4 * _PARENT_MASS["H"]
        + _PARENT_MASS["O"],
    ),
    "[M+CH3CN+H]+": _neutral_affine(
        1,
        1,
        _PARENT_PROTON
        + 2 * _PARENT_MASS["C"]
        + 3 * _PARENT_MASS["H"]
        + _PARENT_MASS["N"],
    ),
    "[M-H]-": _neutral_affine(1, 1, -_PARENT_PROTON),
    "[M-H2O-H]-": _neutral_affine(1, 1, -_PARENT_PROTON - _PARENT_H2O),
    "[M+CH2O2-H]-": _neutral_affine(1, 1, _PARENT_FORMATE - _PARENT_PROTON),
    "[M+C2H4O2-H]-": _neutral_affine(1, 1, _PARENT_ACETATE - _PARENT_PROTON),
    "[M+Cl]-": _neutral_affine(1, 1, _PARENT_MASS["Cl"] + _PARENT_ELECTRON),
    "[M+Br]-": _neutral_affine(1, 1, _PARENT_MASS["Br"] + _PARENT_ELECTRON),
    "[M]-": _neutral_affine(1, 1, _PARENT_ELECTRON),
    "[M-2H]-": _neutral_affine(1, 2, -2 * _PARENT_PROTON),
    "[M+Na-2H]-": _neutral_affine(1, 1, _PARENT_MASS["Na"] - 2 * _PARENT_PROTON),
    "[2M+H]+": _neutral_affine(2, 1, _PARENT_PROTON),
    "[2M+Na]+": _neutral_affine(2, 1, _PARENT_MASS["Na"] - _PARENT_ELECTRON),
    "[2M+NH4]+": _neutral_affine(2, 1, _PARENT_NH4 - _PARENT_ELECTRON),
    "[2M+K]+": _neutral_affine(2, 1, _PARENT_MASS["K"] - _PARENT_ELECTRON),
    "[2M-H]-": _neutral_affine(2, 1, -_PARENT_PROTON),
    "[2M+CH2O2-H]-": _neutral_affine(2, 1, _PARENT_FORMATE - _PARENT_PROTON),
    "[2M+C2H4O2-H]-": _neutral_affine(2, 1, _PARENT_ACETATE - _PARENT_PROTON),
    "[2M+Na-2H]-": _neutral_affine(2, 1, _PARENT_MASS["Na"] - 2 * _PARENT_PROTON),
    "[3M+H]+": _neutral_affine(3, 1, _PARENT_PROTON),
    "[3M-H]-": _neutral_affine(3, 1, -_PARENT_PROTON),
}


def sha256_file(path: str | Path, block_size: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_assets(root: Path) -> tuple[dict[str, Path], dict[str, Any]]:
    manifest_path = root / "CASMI_DYNAMIC_ASSET_MANIFEST.json"
    if sha256_file(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("dynamic asset manifest hash drift")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})
    required = {
        "c02_checkpoint",
        "c02_model_module",
        "c02_protocol",
        "c02_runtime_module",
        "chemberta_bundle_dir",
        "dreams_runtime_dir",
        "dreams_state",
        "v4_checkpoint",
        "v4_runtime_base",
        "class1_runtime_dir",
        "class1_artifact_dir",
        "prepare_fiddle_script",
        "profile_fiddle_script",
        "fiddle_root",
        "fiddle_config",
        "fiddle_formula_weight",
        "fiddle_rescore_weight",
    }
    if not required.issubset(artifacts):
        raise RuntimeError(f"dynamic manifest misses roles: {sorted(required - set(artifacts))}")
    resolved = {role: (root / artifacts[role]["path"]).resolve() for role in required}
    for role, path in resolved.items():
        if not path.exists() or path.is_symlink():
            raise RuntimeError(f"missing or symlinked asset {role}: {path}")
    expected = {
        "c02_checkpoint": EXPECTED_C02_CHECKPOINT_SHA256,
        "v4_checkpoint": EXPECTED_V4_CHECKPOINT_SHA256,
        "dreams_state": EXPECTED_DREAMS_STATE_SHA256,
        "fiddle_formula_weight": EXPECTED_FIDDLE_FORMULA_SHA256,
        "fiddle_rescore_weight": EXPECTED_FIDDLE_RESCORE_SHA256,
    }
    for role, digest in expected.items():
        record = artifacts[role]
        if record.get("sha256") != digest or sha256_file(resolved[role]) != digest:
            raise RuntimeError(f"asset hash drift: {role}")
    for filename, digest in FIDDLE_DEPENDENCIES.items():
        path = (root / "wheels" / filename).resolve()
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            raise RuntimeError(f"FIDDLE dependency drift: {filename}")
        resolved[f"fiddle_dependency_{filename}"] = path
    return resolved, manifest


def _as_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


def _mapping_value(mapping: dict[str, Any], molecule_id: str) -> Any:
    value = mapping.get(molecule_id)
    if value is None and molecule_id.lstrip("-").isdigit():
        value = mapping.get(str(int(molecule_id)))
    return value


def collect_candidates(
    candidate_input_path: Path,
    parent_path: Path,
    official_identity,
) -> tuple[
    list[str],
    list[str],
    dict[str, list[dict[str, Any]]],
    dict[str, int],
    dict[str, Any],
]:
    raw = json.loads(candidate_input_path.read_text(encoding="utf-8"))
    parent = pd.read_csv(parent_path, dtype=str, keep_default_na=False)
    if list(parent.columns) != ["molecule_id", "smiles"]:
        raise RuntimeError("unexpected parent schema")
    parent_molecule_order = parent.molecule_id.astype(str).tolist()
    sources = ("prefusion", "engine2", "pubchem", "base_tail", "fusion_overflow")
    if set(raw) != set(sources):
        raise RuntimeError("unexpected parent candidate-input schema")
    by_query: dict[str, list[dict[str, Any]]] = {}
    skipped = {"invalid": 0, "blank": 0, "duplicate_identity": 0}
    eligible_molecule_order: list[str] = []
    ineligible_molecule_order: list[str] = []
    candidate_union_sizes: dict[str, int] = {}
    parent_candidate_widths: dict[str, int] = {}
    for parent_row in parent.itertuples(index=False):
        molecule_id = str(parent_row.molecule_id)
        parent_candidate_widths[molecule_id] = len(str(parent_row.smiles).split(";"))
        source_lists: dict[str, list[str]] = {
            "anchor": str(parent_row.smiles).split(";"),
        }
        source_lists["prefusion"] = _as_list(_mapping_value(raw["prefusion"], molecule_id))
        engine = _mapping_value(raw["engine2"], molecule_id)
        source_lists["engine2"] = _as_list(engine.get("smiles")) if isinstance(engine, dict) else []
        pubchem = _mapping_value(raw["pubchem"], molecule_id)
        source_lists["pubchem"] = _as_list(pubchem.get("pc")) if isinstance(pubchem, dict) else []
        source_lists["base_tail"] = _as_list(_mapping_value(raw["base_tail"], molecule_id))
        source_lists["fusion_overflow"] = _as_list(_mapping_value(raw["fusion_overflow"], molecule_id))
        records: dict[str, dict[str, Any]] = {}
        for source, values in source_lists.items():
            for source_rank, smiles in enumerate(values, 1):
                if not smiles or ";" in smiles:
                    skipped["blank"] += 1
                    continue
                try:
                    identity, output_smiles = official_identity(smiles)
                except Exception:
                    skipped["invalid"] += 1
                    continue
                record = records.get(identity)
                if record is None:
                    record = {
                        "official_metric_identity": identity,
                        "output_smiles": output_smiles,
                        "sources": {},
                        "anchor_rank": 0,
                    }
                    records[identity] = record
                else:
                    skipped["duplicate_identity"] += 1
                record["sources"].setdefault(source, int(source_rank))
                if source == "anchor" and not record["anchor_rank"]:
                    record["anchor_rank"] = int(source_rank)
        anchor_count = sum(record["anchor_rank"] > 0 for record in records.values())
        if anchor_count < 1:
            raise RuntimeError(f"parent retains no valid official identity for {molecule_id}")
        ordered = sorted(
            records.values(),
            key=lambda record: (
                0 if record["anchor_rank"] else 1,
                record["anchor_rank"] or 10**9,
                min(record["sources"].values()),
                record["official_metric_identity"],
            ),
        )
        candidate_union_sizes[molecule_id] = len(ordered)
        if len(ordered) < MIN_CANDIDATE_UNION_IDENTITIES:
            ineligible_molecule_order.append(molecule_id)
            continue
        eligible_molecule_order.append(molecule_id)
        by_query[molecule_id] = ordered
    if not eligible_molecule_order:
        raise RuntimeError("no candidate-rich query is eligible for compact scoring")
    eligible_sizes = [candidate_union_sizes[mid] for mid in eligible_molecule_order]
    ineligible_sizes = [candidate_union_sizes[mid] for mid in ineligible_molecule_order]
    eligible_widths = [parent_candidate_widths[mid] for mid in eligible_molecule_order]
    ineligible_widths = [parent_candidate_widths[mid] for mid in ineligible_molecule_order]
    scope = {
        "candidate_union_minimum": MIN_CANDIDATE_UNION_IDENTITIES,
        "parent_query_count": len(parent_molecule_order),
        "eligible_query_count": len(eligible_molecule_order),
        "ineligible_query_count": len(ineligible_molecule_order),
        "parent_molecule_order": parent_molecule_order,
        "eligible_molecule_ids": eligible_molecule_order,
        "ineligible_molecule_ids": ineligible_molecule_order,
        "candidate_union_size_min": min(candidate_union_sizes.values()),
        "candidate_union_size_max": max(candidate_union_sizes.values()),
        "eligible_candidate_union_size_min": min(eligible_sizes),
        "eligible_candidate_union_size_max": max(eligible_sizes),
        "ineligible_candidate_union_size_min": min(ineligible_sizes) if ineligible_sizes else None,
        "ineligible_candidate_union_size_max": max(ineligible_sizes) if ineligible_sizes else None,
        "candidate_union_sizes": candidate_union_sizes,
        "parent_candidate_widths": parent_candidate_widths,
        "eligible_parent_width_min": min(eligible_widths),
        "eligible_parent_width_max": max(eligible_widths),
        "ineligible_parent_width_min": min(ineligible_widths) if ineligible_widths else None,
        "ineligible_parent_width_max": max(ineligible_widths) if ineligible_widths else None,
    }
    return parent_molecule_order, eligible_molecule_order, by_query, skipped, scope


def run_fiddle(test_path: Path, assets: dict[str, Path], work: Path) -> pd.DataFrame:
    fiddle_work = work / "fiddle"
    fiddle_work.mkdir(parents=True)
    mgf = fiddle_work / "query.mgf"
    output = fiddle_work / "predictions.csv"
    profile = fiddle_work / "profile"
    dependency_site = fiddle_work / "dependency_site"
    dependency_paths = [
        assets[f"fiddle_dependency_{filename}"] for filename in FIDDLE_DEPENDENCIES
    ]
    install = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-index",
            "--no-deps",
            "--target",
            str(dependency_site),
            *map(str, dependency_paths),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if install.returncode != 0:
        raise RuntimeError(f"FIDDLE dependency install failed: {(install.stdout + install.stderr)[-8000:]}")
    environment = os.environ.copy()
    environment.update({
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "PYTHONPATH": (
            str(dependency_site)
            + os.pathsep
            + str(assets["fiddle_root"])
            + os.pathsep
            + environment.get("PYTHONPATH", "")
        ),
    })
    commands = [
        [sys.executable, str(assets["prepare_fiddle_script"]), "--test", str(test_path), "--out", str(mgf)],
        [
            sys.executable,
            str(assets["fiddle_root"] / "run_fiddle.py"),
            "--test_data", str(mgf),
            "--config_path", str(assets["fiddle_config"]),
            "--resume_path", str(assets["fiddle_formula_weight"]),
            "--rescore_resume_path", str(assets["fiddle_rescore_weight"]),
            "--result_path", str(output),
            "--device", "0",
        ],
        [
            sys.executable,
            str(assets["profile_fiddle_script"]),
            "--fiddle-output", str(output),
            "--mapping", str(mgf.with_suffix(".mapping.parquet")),
            "--test", str(test_path),
            "--out", str(profile),
        ],
    ]
    for index, command in enumerate(commands):
        log_path = fiddle_work / f"stage_{index}.log"
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            process = subprocess.run(
                command,
                cwd=assets["fiddle_root"] if index == 1 else None,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if process.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
            raise RuntimeError(f"FIDDLE stage {index} failed: {tail}")
    formula_path = profile / "fiddle_molecule_formula_ranks.parquet"
    frame = pd.read_parquet(formula_path)
    required = {"molecule_id", "formula", "formula_rank"}
    if not required.issubset(frame.columns):
        raise RuntimeError("unexpected FIDDLE formula schema")
    frame["molecule_id"] = frame.molecule_id.astype(str)
    frame["formula"] = frame.formula.astype(str)
    frame["formula_rank"] = pd.to_numeric(frame.formula_rank, errors="raise").astype(int)
    if frame.duplicated(["molecule_id", "formula"]).any():
        raise RuntimeError("duplicate FIDDLE molecule/formula rows")
    return frame


def neutral_masses(test: pd.DataFrame, molecule_order: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for molecule_id in molecule_order:
        group = test.loc[test.molecule_id.astype(str).eq(molecule_id)]
        estimates = []
        for row in group.itertuples(index=False):
            adjustment = MASS_ADJUSTMENTS.get(str(row.adduct))
            if adjustment is None:
                continue
            scale, offset = adjustment
            value = float(row.precursor_mz) * scale + offset
            if np.isfinite(value) and value > 0:
                estimates.append(value)
        if not estimates:
            raise RuntimeError(f"no supported neutral-mass estimate for {molecule_id}")
        values[molecule_id] = float(np.median(estimates))
    return values


@torch.inference_mode()
def encode_v4_structures(model, fingerprints: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    output = np.empty((len(fingerprints), 256), dtype=np.float32)
    for start in range(0, len(fingerprints), batch_size):
        stop = min(start + batch_size, len(fingerprints))
        tensor = torch.from_numpy(fingerprints[start:stop]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoded = model.structure(tensor)
        output[start:stop] = encoded.float().cpu().numpy()
    if not np.isfinite(output).all():
        raise RuntimeError("nonfinite V4 structure representations")
    return output


def candidate_fingerprints(smiles: Iterable[str]) -> np.ndarray:
    molecules = [Chem.MolFromSmiles(str(value)) for value in smiles]
    if any(molecule is None for molecule in molecules):
        raise RuntimeError("invalid canonical candidate reached fingerprint stage")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    vectors = generator.GetFingerprints(molecules, numThreads=max(1, os.cpu_count() or 1))
    binary = b"".join(DataStructs.BitVectToBinaryText(value) for value in vectors)
    packed = np.frombuffer(binary, dtype=np.uint8).reshape(len(molecules), 256)
    return np.unpackbits(packed, axis=1, bitorder="little").astype(np.float32, copy=False)


def exact_rank(scores: np.ndarray, identities: np.ndarray) -> np.ndarray:
    order = np.lexsort((identities, -np.asarray(scores, dtype=np.float64)))
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ranks


def formula_ranks(formulas: np.ndarray, exact_masses: np.ndarray, neutral_mass: float) -> np.ndarray:
    best: dict[str, float] = {}
    for formula, mass in zip(formulas, exact_masses, strict=True):
        error = abs(float(mass) - float(neutral_mass))
        best[str(formula)] = min(best.get(str(formula), float("inf")), error)
    order = sorted(best, key=lambda formula: (best[formula], formula))
    lookup = {formula: rank for rank, formula in enumerate(order, 1)}
    return np.asarray([lookup[str(formula)] for formula in formulas], dtype=np.int32)


def class1_mass_universe(class1_index) -> tuple[np.ndarray, np.ndarray]:
    unique = (
        class1_index.meta[["inchikey14", "normalized_smiles"]]
        .drop_duplicates("inchikey14", keep="first")
        .sort_values("inchikey14", kind="stable")
    )
    keys: list[str] = []
    masses: list[float] = []
    for row in unique.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(row.normalized_smiles))
        if molecule is None:
            raise RuntimeError(f"Class1 public structure is invalid: {row.inchikey14}")
        keys.append(str(row.inchikey14))
        masses.append(float(Descriptors.ExactMolWt(molecule)))
    key_values = np.asarray(keys, dtype="U14")
    mass_values = np.asarray(masses, dtype=np.float64)
    order = np.lexsort((key_values, mass_values))
    return key_values[order], mass_values[order]


def native_cuda_bf16_supported() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.get_device_capability()[0] >= 8)


@contextlib.contextmanager
def compatible_cuda_autocast():
    """Translate the frozen runtimes' BF16 request on pre-Ampere GPUs.

    The exact bundled V4 and C02 functions request CUDA BF16 internally.  A
    Kaggle T4 (compute capability 7.5) cannot execute that dtype.  Keep BF16
    on capable devices and substitute CUDA FP16 only while calling those
    hash-bound functions on a T4.  Restoring ``torch.autocast`` in ``finally``
    prevents this compatibility shim from leaking into later stages.
    """
    original = torch.autocast
    force_fp16 = os.environ.get("CASMI_FORCE_CUDA_FP16_VALIDATION", "0")
    if force_fp16 not in {"0", "1"}:
        raise RuntimeError("CASMI_FORCE_CUDA_FP16_VALIDATION must be 0 or 1")
    bf16_supported = native_cuda_bf16_supported() and force_fp16 != "1"
    effective_dtype = torch.bfloat16 if bf16_supported else torch.float16
    if bf16_supported:
        yield effective_dtype
        return

    def autocast_compatible(*args, **kwargs):
        positional = list(args)
        device_type = kwargs.get("device_type", positional[0] if positional else None)
        requested_dtype = kwargs.get(
            "dtype", positional[1] if len(positional) > 1 else None
        )
        if device_type == "cuda" and requested_dtype is torch.bfloat16:
            if "dtype" in kwargs:
                kwargs["dtype"] = torch.float16
            elif len(positional) > 1:
                positional[1] = torch.float16
            else:
                kwargs["dtype"] = torch.float16
        return original(*positional, **kwargs)

    torch.autocast = autocast_compatible
    try:
        yield effective_dtype
    finally:
        torch.autocast = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate-inputs", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.work.exists() or args.output.exists() or args.receipt.exists():
        raise FileExistsError("compact scorer outputs must be new")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"official RDKit 2026.03.3 required, got {rdBase.rdkitVersion}")
    if not torch.cuda.is_available():
        raise RuntimeError("compact scorer requires CUDA")
    args.work.mkdir(parents=True)
    started = time.monotonic()
    assets, manifest = resolve_assets(args.asset_root.resolve())

    v4_dir = assets["v4_runtime_base"].parent
    sys.path.insert(0, str(v4_dir))
    v4_runtime = load_module(assets["v4_runtime_base"], "_casmi_compact_v4_runtime")
    c02_runtime = load_module(assets["c02_runtime_module"], "_casmi_compact_c02_runtime")
    c02_runtime.verify_assets(
        assets["c02_protocol"],
        assets["c02_model_module"],
        assets["c02_checkpoint"],
        assets["chemberta_bundle_dir"],
    )
    parent_molecule_order, molecule_order, candidates, skipped, candidate_scope = collect_candidates(
        args.candidate_inputs,
        args.parent,
        v4_runtime.official_identity_and_output_smiles,
    )
    anchor_unique_counts = {
        molecule_id: sum(record["anchor_rank"] > 0 for record in candidates[molecule_id])
        for molecule_id in molecule_order
    }
    all_smiles: list[str] = []
    smiles_index: dict[str, int] = {}
    for molecule_id in molecule_order:
        for record in candidates[molecule_id]:
            smiles = str(record["output_smiles"])
            if smiles not in smiles_index:
                smiles_index[smiles] = len(all_smiles)
                all_smiles.append(smiles)
            record["global_smiles_index"] = smiles_index[smiles]
    if not all_smiles:
        raise RuntimeError("empty compact candidate union")

    full_test = pd.read_parquet(args.test)
    full_test["molecule_id"] = full_test.molecule_id.astype(str)
    observed_order = full_test.molecule_id.drop_duplicates().tolist()
    if observed_order != parent_molecule_order:
        raise RuntimeError("test query order differs from parent")
    eligible_set = set(molecule_order)
    test = full_test.loc[full_test.molecule_id.isin(eligible_set)].copy()
    filtered_order = test.molecule_id.drop_duplicates().tolist()
    if filtered_order != molecule_order:
        raise RuntimeError("eligible test query order differs from candidate scope")
    filtered_test_path = args.work / "eligible_test.parquet"
    test.to_parquet(filtered_test_path, index=False)
    masses = neutral_masses(test, molecule_order)
    fiddle = run_fiddle(filtered_test_path, assets, args.work)
    fiddle_lookup = {
        (str(row.molecule_id), str(row.formula)): int(row.formula_rank)
        for row in fiddle.itertuples(index=False)
    }

    device = torch.device("cuda")
    dreams_model, dreams_preprocess = v4_runtime.load_dreams(
        assets["dreams_runtime_dir"], assets["dreams_state"], device
    )
    raw_dreams = v4_runtime.embed_query_spectra(
        test, dreams_model, dreams_preprocess, device, batch_size=128, deadline=float("inf")
    )
    del dreams_model
    torch.cuda.empty_cache()

    v4_model = v4_runtime.load_v4(assets["v4_checkpoint"], device)
    packed_fingerprints = candidate_fingerprints(all_smiles)
    with compatible_cuda_autocast() as effective_autocast_dtype:
        query_v4 = v4_runtime.encode_query_representations(
            v4_model, raw_dreams, test, molecule_order, device, batch_size=512
        )
        molecule_v4 = encode_v4_structures(
            v4_model, packed_fingerprints, device, batch_size=4096
        )
    del v4_model, packed_fingerprints
    torch.cuda.empty_cache()

    c02_model, c02_model_module = c02_runtime.load_c02_model(
        assets["c02_model_module"], assets["c02_checkpoint"], device
    )
    with compatible_cuda_autocast():
        spectrum_c02 = c02_runtime.encode_c02_spectra(
            c02_model,
            raw_dreams,
            test.adduct.astype(str).tolist(),
            test.precursor_mz.to_numpy(np.float64),
            c02_model_module,
            device,
            batch_size=1024,
        )
    query_c02 = c02_runtime.aggregate_c02_queries(
        spectrum_c02, test.molecule_id.tolist(), molecule_order
    )
    tokenizer, chemberta, max_length = c02_runtime.load_chemberta(
        assets["chemberta_bundle_dir"], device
    )
    with compatible_cuda_autocast():
        chemberta_values = c02_runtime.encode_chemberta_smiles(
            all_smiles, tokenizer, chemberta, max_length, device, batch_size=256
        )
    del tokenizer, chemberta
    torch.cuda.empty_cache()
    with compatible_cuda_autocast():
        molecule_c02 = c02_runtime.encode_c02_molecules(
            c02_model, chemberta_values, device, batch_size=4096
        )
    del c02_model, chemberta_values, spectrum_c02
    torch.cuda.empty_cache()

    formulas: list[str] = []
    exact_masses: list[float] = []
    for smiles in all_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise RuntimeError("canonical candidate became invalid")
        formulas.append(rdMolDescriptors.CalcMolFormula(molecule))
        exact_masses.append(float(Descriptors.ExactMolWt(molecule)))
    formulas_array = np.asarray(formulas, dtype=str)
    exact_mass_array = np.asarray(exact_masses, dtype=np.float64)
    class1 = v4_runtime.load_class1(
        assets["class1_runtime_dir"], assets["class1_artifact_dir"]
    )
    class1_keys_by_mass, class1_masses = class1_mass_universe(class1)

    evidence_rows: list[dict[str, Any]] = []
    for query_index, molecule_id in enumerate(molecule_order):
        records = candidates[molecule_id]
        global_indices = np.asarray(
            [int(record["global_smiles_index"]) for record in records], dtype=np.int64
        )
        identities = np.asarray(
            [str(record["official_metric_identity"]) for record in records], dtype=str
        )
        c02_scores = molecule_c02[global_indices] @ query_c02[query_index]
        v4_scores = molecule_v4[global_indices] @ query_v4[query_index]
        c02_rank = exact_rank(c02_scores, identities)
        v4_rank = exact_rank(v4_scores, identities)
        rrf_score = 1.0 / (60.0 + c02_rank) + 1.0 / (60.0 + v4_rank)
        rrf_rank = exact_rank(rrf_score, identities)
        query_formulas = formulas_array[global_indices]
        mass_formula_rank = formula_ranks(
            query_formulas, exact_mass_array[global_indices], masses[molecule_id]
        )
        candidate_masses = exact_mass_array[global_indices]
        mass_ppm_error = (
            np.abs(candidate_masses - masses[molecule_id])
            / max(abs(masses[molecule_id]), 1e-12)
            * 1e6
        )
        mass_within_12ppm = mass_ppm_error <= 12.0 + 1e-9
        fiddle_rank = np.asarray(
            [fiddle_lookup.get((molecule_id, str(formula)), 0) for formula in query_formulas],
            dtype=np.int32,
        )
        formula_agreement = (
            (mass_formula_rank == 1)
            & (fiddle_rank == 1)
            & mass_within_12ppm
        )
        # Neutral-mass formula rank is the primary ordering key. FIDDLE is
        # deliberately confidence-only: its rank-1 agreement can gate a later
        # promotion, but a weaker mass formula can never jump a stronger one.
        formula_order = np.lexsort((identities, rrf_rank, mass_formula_rank))
        formula_rank = np.empty(len(records), dtype=np.int32)
        formula_rank[formula_order] = np.arange(1, len(records) + 1, dtype=np.int32)
        fiddle_tier = np.where((fiddle_rank == 1) & mass_within_12ppm, 0, 1)
        fiddle_order = np.lexsort(
            (identities, rrf_rank, mass_formula_rank, fiddle_tier)
        )
        fiddle_structure_rank = np.empty(len(records), dtype=np.int32)
        fiddle_structure_rank[fiddle_order] = np.arange(
            1, len(records) + 1, dtype=np.int32
        )

        spectrum_positions = np.flatnonzero(test.molecule_id.to_numpy(str) == molecule_id)
        spectral_frame = pd.DataFrame({
            "candidate_row_id": np.arange(len(records), dtype=np.int64),
            "query_index": np.full(len(records), query_index, dtype=np.int32),
            "molecule_id": molecule_id,
            "metric_identity": identities,
        })
        sparse = v4_runtime.spectral_rows(
            spectral_frame,
            raw_dreams[spectrum_positions],
            test.iloc[spectrum_positions].ionization_mode.astype(str).to_numpy(),
            class1,
        )
        public_rank = np.zeros(len(records), dtype=np.int32)
        public_score = np.full(len(records), np.nan, dtype=np.float32)
        for row in sparse.itertuples(index=False):
            public_rank[int(row.candidate_row_id)] = int(row.public_spectral_rank)
            public_score[int(row.candidate_row_id)] = float(row.public_spectral_score)
        neutral_mass = float(masses[molecule_id])
        class1_low = int(np.searchsorted(class1_masses, neutral_mass * (1.0 - 12e-6), side="left"))
        class1_high = int(np.searchsorted(class1_masses, neutral_mass * (1.0 + 12e-6), side="right"))
        gate_keys = list(dict.fromkeys([
            *class1_keys_by_mass[class1_low:class1_high].astype(str).tolist(),
            *identities.astype(str).tolist(),
        ]))
        public_hit = class1.search(
            raw_dreams[spectrum_positions],
            test.iloc[spectrum_positions].ionization_mode.astype(str).to_numpy(),
            gate_keys,
        )
        public_gate = np.zeros(len(records), dtype=bool)
        if public_hit.promote and str(public_hit.top_inchikey14) in set(identities):
            hit_positions = np.flatnonzero(identities == str(public_hit.top_inchikey14))
            if len(hit_positions) != 1 or public_rank[int(hit_positions[0])] != 1:
                raise RuntimeError(f"Class1 hard-gate identity/rank drift for {molecule_id}")
            public_gate[int(hit_positions[0])] = True

        for position, record in enumerate(records):
            upstream_sources = {key for key in record["sources"] if key != "anchor"}
            independent_families = set()
            if upstream_sources.intersection({"prefusion", "base_tail"}):
                independent_families.add("parent_main")
            if "engine2" in upstream_sources:
                independent_families.add("engine2")
            if "pubchem" in upstream_sources:
                independent_families.add("pubchem")
            evidence_rows.append({
                "query_index": query_index,
                "molecule_id": molecule_id,
                "official_metric_identity": identities[position],
                "output_smiles": str(record["output_smiles"]),
                "candidate_sources": ";".join(sorted(upstream_sources)),
                "source_families": ";".join(sorted(independent_families)),
                "source_count": len(independent_families),
                "anchor_rank": int(record["anchor_rank"]),
                "c02_score": float(c02_scores[position]),
                "c02_rank": int(c02_rank[position]),
                "v4_score": float(v4_scores[position]),
                "v4_rank": int(v4_rank[position]),
                "c02_v4_rrf60_score": float(rrf_score[position]),
                "c02_v4_rrf60_rank": int(rrf_rank[position]),
                "molecular_formula": str(query_formulas[position]),
                "mass_formula_rank": int(mass_formula_rank[position]),
                "mass_formula_ppm_error": float(mass_ppm_error[position]),
                "mass_formula_within_12ppm": bool(mass_within_12ppm[position]),
                "fiddle_formula_rank": int(fiddle_rank[position]),
                "formula_rank1_agreement": bool(formula_agreement[position]),
                "c02_v4_formula_rank": int(formula_rank[position]),
                "c02_v4_fiddle_rank": int(fiddle_structure_rank[position]),
                "public_spectral_score": float(public_score[position]),
                "public_spectral_rank": int(public_rank[position]),
                "public_gate_selected": bool(public_gate[position]),
                "public_top_score": float(public_hit.top_score),
                "public_score_margin": float(public_hit.margin),
                "public_min_query_score": float(public_hit.min_query_score),
                "public_vote_fraction": float(public_hit.vote_fraction),
                "public_source_library_count": int(public_hit.source_library_count),
                "public_query_count": int(public_hit.query_count),
                "meta_rank": 0,
                "n1_rank": 0,
            })
    evidence = pd.DataFrame(evidence_rows)
    evidence.to_parquet(args.output, index=False, row_group_size=4096)
    receipt = {
        "status": "PASS_COMPACT_GPU_EVIDENCE",
        "asset_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "rdkit_version": rdBase.rdkitVersion,
        "device": torch.cuda.get_device_name(0),
        "query_count": len(molecule_order),
        "parent_query_count": len(parent_molecule_order),
        "parent_molecule_order": parent_molecule_order,
        "candidate_union_minimum": MIN_CANDIDATE_UNION_IDENTITIES,
        "eligible_molecule_ids": candidate_scope["eligible_molecule_ids"],
        "ineligible_molecule_ids": candidate_scope["ineligible_molecule_ids"],
        "ineligible_query_count": candidate_scope["ineligible_query_count"],
        "candidate_union_size_min": candidate_scope["candidate_union_size_min"],
        "candidate_union_size_max": candidate_scope["candidate_union_size_max"],
        "eligible_candidate_union_size_min": candidate_scope["eligible_candidate_union_size_min"],
        "eligible_candidate_union_size_max": candidate_scope["eligible_candidate_union_size_max"],
        "ineligible_candidate_union_size_min": candidate_scope["ineligible_candidate_union_size_min"],
        "ineligible_candidate_union_size_max": candidate_scope["ineligible_candidate_union_size_max"],
        "candidate_union_sizes": candidate_scope["candidate_union_sizes"],
        "parent_candidate_widths": candidate_scope["parent_candidate_widths"],
        "eligible_parent_width_min": candidate_scope["eligible_parent_width_min"],
        "eligible_parent_width_max": candidate_scope["eligible_parent_width_max"],
        "ineligible_parent_width_min": candidate_scope["ineligible_parent_width_min"],
        "ineligible_parent_width_max": candidate_scope["ineligible_parent_width_max"],
        "candidate_rows": len(evidence),
        "unique_output_smiles": len(all_smiles),
        "parent_candidate_sources": sorted(raw for raw in ("prefusion", "engine2", "pubchem", "base_tail", "fusion_overflow")),
        "parent_anchor_includes_five_fold_safe_fpnet": True,
        "parent_unique_anchor_count_min": min(anchor_unique_counts.values()),
        "parent_unique_anchor_count_max": max(anchor_unique_counts.values()),
        "parent_queries_with_identity_collisions": sorted(
            molecule_id
            for molecule_id, count in anchor_unique_counts.items()
            if count < 25
        ),
        "meta_ranker_enabled": False,
        "meta_ranker_reason": "disabled outside its validated COCONUT-only feature domain",
        "class1_weight_for_downstream_blend": 0.25,
        "formula_rank_outputs": {
            "c02_v4_formula_rank": "neutral-mass formula first, then C02/V4 RRF60",
            "c02_v4_fiddle_rank": "FIDDLE rank-1 formulas within 12 ppm first, then neutral-mass formula and C02/V4 RRF60",
        },
        "cuda_autocast_policy": "native BF16 when supported, otherwise FP16 for Kaggle T4 compatibility",
        "cuda_hardware_native_bf16_supported": native_cuda_bf16_supported(),
        "cuda_native_bf16_used": bool(effective_autocast_dtype == torch.bfloat16),
        "cuda_fp16_forced_for_validation": (
            os.environ.get("CASMI_FORCE_CUDA_FP16_VALIDATION", "0") == "1"
        ),
        "effective_cuda_autocast_dtype": str(effective_autocast_dtype),
        "gpu_batch_sizes": {
            "dreams_spectra": 128,
            "v4_queries": 512,
            "v4_structures": 4096,
            "c02_spectra": 1024,
            "chemberta_smiles": 256,
            "c02_molecules": 4096,
        },
        "class1_gate_candidate_universe": "all public Class1 identities in a conservative 12 ppm neutral-mass window plus compact-union identities",
        "fiddle_dependency_hashes": FIDDLE_DEPENDENCIES,
        "internal_runtime_limit_applied": False,
        "skipped_candidates": skipped,
        "input_hashes_sha256": {
            "test": sha256_file(args.test),
            "eligible_test": sha256_file(filtered_test_path),
            "parent": sha256_file(args.parent),
            "candidate_inputs": sha256_file(args.candidate_inputs),
        },
        "output_sha256": sha256_file(args.output),
        "elapsed_seconds": time.monotonic() - started,
    }
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Guarded policies on top of the exact N50 neural-ensemble parent.

Rank one is immutable. Neural probes make at most one adjacent swap in ranks
2--10 using the public consensus reciprocal-rank ingredients. Compact evidence
is rebound by exact candidate SMILES before an MIDX policy runs; old positions
are never zipped to a newly ordered parent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import midx_portfolio_policy as midx


MODES = (
    "n50_control",
    "n40_publiclean",
    "n60_retrainedlean",
    "n50_elite_borda20",
    "n50_moderate_tail",
)
RETRAINED_WEIGHT = {
    "n50_control": 0.50,
    "n40_publiclean": 0.40,
    "n60_retrainedlean": 0.60,
    "n50_elite_borda20": 0.50,
    "n50_moderate_tail": 0.50,
}
MIDX_MODE = {
    "n50_elite_borda20": "elite_borda20",
    "n50_moderate_tail": "moderate_tail",
}
RRF_OFFSET = 3.0
MID_WEIGHT = 0.75


def official_identity_and_output_smiles(smiles: str) -> tuple[str, str]:
    """Replay the exact competition metric identity used by the compact scorer.

    The submitted token is intentionally returned only as a diagnostic canonical
    representation.  Rebinding below always preserves the original parent token.
    RDKit is imported lazily because the public parent installs the pinned offline
    wheel before this policy executes.
    """
    from rdkit import Chem
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("parent structure is invalid")
    Chem.RemoveStereochemistry(molecule)
    output_smiles = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=False
    )
    if not output_smiles:
        raise ValueError("parent structure lacks official output SMILES")
    official = Chem.Mol(molecule)
    official = rdMolStandardize.TautomerEnumerator().Canonicalize(official)
    Chem.RemoveStereochemistry(official)
    key = inchi.MolToInchiKey(official)
    if not key or len(key.split("-")[0]) != 14:
        raise ValueError("parent structure lacks a metric identity")
    identity = key.split("-")[0]
    replay = Chem.MolFromSmiles(output_smiles)
    if replay is None:
        raise ValueError("official output SMILES is invalid")
    Chem.RemoveStereochemistry(replay)
    replay = rdMolStandardize.TautomerEnumerator().Canonicalize(replay)
    Chem.RemoveStereochemistry(replay)
    replay_key = inchi.MolToInchiKey(replay)
    if not replay_key or replay_key.split("-")[0] != identity:
        raise ValueError("official output SMILES identity replay drift")
    return identity, output_smiles


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parent(frame: pd.DataFrame) -> pd.DataFrame:
    if list(frame.columns) != ["molecule_id", "smiles"]:
        raise ValueError("parent columns must be molecule_id,smiles")
    result = frame.copy()
    result["molecule_id"] = result.molecule_id.astype(str)
    result["smiles"] = result.smiles.astype(str)
    if result.molecule_id.eq("").any() or not result.molecule_id.is_unique:
        raise ValueError("invalid parent ids")
    for row in result.itertuples(index=False):
        tokens = str(row.smiles).split(";")
        if not (1 <= len(tokens) <= 25 and all(tokens) and len(tokens) == len(set(tokens))):
            raise ValueError(f"invalid parent candidates for {row.molecule_id}")
    return result


def _neural(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"molecule_id", "smiles", "neural_score", "baseline_rank", "neural_ok"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} neural frame missing {sorted(missing)}")
    result = frame.copy()
    result["molecule_id"] = result.molecule_id.astype(str)
    result["smiles"] = result.smiles.astype(str)
    result["neural_score"] = pd.to_numeric(result.neural_score, errors="coerce")
    result["baseline_rank"] = pd.to_numeric(result.baseline_rank, errors="coerce")
    result["neural_ok"] = result.neural_ok.astype(bool)
    if result.duplicated(["molecule_id", "smiles"]).any():
        raise ValueError(f"{label} neural frame duplicates")
    return result


def blend_neural_frames(public: pd.DataFrame, retrained: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Blend two score tables by molecule/candidate identity."""
    if not 0 <= float(weight) <= 1:
        raise ValueError("weight outside [0,1]")
    a, b = _neural(public, "public"), _neural(retrained, "retrained")
    keys = ["molecule_id", "smiles"]
    merged = a.merge(
        b[keys + ["neural_score", "neural_ok"]], on=keys, how="left",
        validate="one_to_one", suffixes=("_public", "_retrained"),
    )

    def z(series: pd.Series) -> pd.Series:
        group = series.groupby(merged.molecule_id, sort=False)
        return (series - group.transform("mean")) / group.transform(
            lambda values: values.std(ddof=0)
        ).clip(lower=1e-6)

    w = float(weight)
    merged["blend"] = ((1-w) * z(merged.neural_score_public.fillna(0.0))
                       + w * z(merged.neural_score_retrained.fillna(0.0)))
    merged["both_ok"] = (merged.neural_ok_public.astype(bool)
                         & merged.neural_ok_retrained.fillna(False).astype(bool)
                         & merged.blend.notna() & merged.baseline_rank.notna())
    merged["neural_rank"] = np.nan
    for _, indices in merged.groupby("molecule_id", sort=False).groups.items():
        valid = merged.loc[list(indices)]
        valid = valid.loc[valid.both_ok]
        if len(valid):
            ranks = valid.blend.rank(method="first", ascending=False)
            merged.loc[ranks.index, "neural_rank"] = ranks.astype(float)
    merged["fused"] = (1.0 / (RRF_OFFSET + merged.baseline_rank.astype(float))
                       + MID_WEIGHT / (RRF_OFFSET + merged.neural_rank.astype(float)))
    return merged


def _neural_policy(parent: pd.DataFrame, public: pd.DataFrame, retrained: pd.DataFrame,
                   weight: float) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    scores = blend_neural_frames(public, retrained, weight).set_index(
        ["molecule_id", "smiles"], drop=False
    )
    rows, events, audit = [], [], []
    for row in parent.itertuples(index=False):
        mid, tokens = str(row.molecule_id), str(row.smiles).split(";")
        result, best = list(tokens), None
        for upper in range(1, min(9, len(tokens)-1)):
            keys = ((mid, tokens[upper]), (mid, tokens[upper+1]))
            if any(key not in scores.index for key in keys):
                continue
            hi, lo = scores.loc[keys[0]], scores.loc[keys[1]]
            if isinstance(hi, pd.DataFrame) or isinstance(lo, pd.DataFrame):
                raise ValueError(f"ambiguous neural identity for {mid}")
            if not bool(hi.both_ok) or not bool(lo.both_ok):
                continue
            gain = float(lo.fused) - float(hi.fused)
            if np.isfinite(gain) and gain > 0 and (best is None or gain > best[0]):
                best = (gain, upper)
        if best is not None:
            gain, upper = best
            demoted, promoted = result[upper], result[upper+1]
            result[upper], result[upper+1] = promoted, demoted
            events.append({"molecule_id": mid, "policy": "alternate_neural_adjacent",
                           "upper_rank": upper+1, "lower_rank": upper+2,
                           "demoted_smiles": demoted, "promoted_smiles": promoted,
                           "fused_score_gain": gain})
        if result[0] != tokens[0] or set(result) != set(tokens):
            raise ValueError(f"rank1/set violation for {mid}")
        rows.append((mid, ";".join(result)))
        audit.append({"molecule_id": mid, "changed": result != tokens,
                      "rank1_changed": result[0] != tokens[0],
                      "event_count": int(result != tokens), "retrained_weight": weight})
    return (pd.DataFrame(rows, columns=["molecule_id", "smiles"]), events,
            pd.DataFrame(audit))


def rebind_compact_to_parent(parent: pd.DataFrame, compact: pd.DataFrame
                             ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Set anchor ranks by exact official identity, never by old position.

    The compact scorer serializes canonical output SMILES, while the public
    parent can retain a different but metric-equivalent spelling.  The parent
    spelling is the submission artifact and is therefore restored byte-for-byte
    after a one-to-one official-identity match.
    """
    required = {"molecule_id", "official_metric_identity", "output_smiles", "anchor_rank"}
    missing = required - set(compact.columns)
    if missing:
        raise ValueError(f"compact evidence missing {sorted(missing)}")
    evidence = compact.copy()
    evidence["molecule_id"] = evidence.molecule_id.astype(str)
    evidence["official_metric_identity"] = evidence.official_metric_identity.astype(str)
    evidence["output_smiles"] = evidence.output_smiles.astype(str)
    evidence["anchor_rank"] = 0
    count = 0
    rebound_tokens = 0
    skipped: list[str] = []
    for row in parent.itertuples(index=False):
        mid = str(row.molecule_id)
        indices = evidence.index[evidence.molecule_id.eq(mid)].tolist()
        if not indices:
            continue
        mapping: dict[str, list[int]] = {}
        for index in indices:
            mapping.setdefault(
                str(evidence.at[index, "official_metric_identity"]), []
            ).append(index)
        tokens = str(row.smiles).split(";")
        assignments: list[tuple[int, int, str]] = []
        parent_identities: list[str] = []
        complete = True
        for rank, token in enumerate(tokens, 1):
            identity, _ = official_identity_and_output_smiles(token)
            parent_identities.append(identity)
            matches = mapping.get(identity, [])
            if len(matches) != 1:
                complete = False
                break
            assignments.append((matches[0], rank, token))
        if len(parent_identities) != len(set(parent_identities)):
            raise ValueError(f"ambiguous parent official identity for {mid}")
        if not complete:
            # Old smoke evidence can lack candidates introduced by a newer
            # parent. Never bind the remaining rows positionally or partially:
            # make the entire query ineligible so the parent row is preserved.
            evidence = evidence.drop(index=indices)
            skipped.append(mid)
            continue
        for index, rank, token in assignments:
            rebound_tokens += int(str(evidence.at[index, "output_smiles"]) != token)
            evidence.at[index, "output_smiles"] = token
            evidence.at[index, "anchor_rank"] = rank
        if int((evidence.loc[indices, "anchor_rank"] > 0).sum()) != len(tokens):
            raise ValueError(f"identity rebind incomplete for {mid}")
        count += 1
    return evidence, {"method": "exact_official_metric_identity_to_parent_token",
                      "positional_zip_used": False, "rebound_query_count": count,
                      "evidence_query_count": int(evidence.molecule_id.nunique()),
                      "parent_token_rebindings": rebound_tokens,
                      "parent_tokens_preserved": True,
                      "official_identity_replay_verified": True,
                      "skipped_incomplete_query_count": len(skipped),
                      "skipped_incomplete_molecule_ids": skipped}


def _validate_compact_scope(
    parent: pd.DataFrame,
    evidence: pd.DataFrame,
    compact_receipt: dict[str, Any],
) -> None:
    """Fail closed before delegating to the MIDX policy's own scope audit."""

    parent_ids = parent.molecule_id.astype(str).tolist()
    parent_widths = {
        str(row.molecule_id): len(str(row.smiles).split(";"))
        for row in parent.itertuples(index=False)
    }
    evidence_ids = list(dict.fromkeys(evidence.molecule_id.astype(str).tolist()))
    eligible = [str(value) for value in compact_receipt.get("eligible_molecule_ids", [])]
    ineligible = [str(value) for value in compact_receipt.get("ineligible_molecule_ids", [])]
    required = {
        "status",
        "parent_molecule_order",
        "parent_candidate_widths",
        "eligible_molecule_ids",
        "ineligible_molecule_ids",
        "query_count",
        "parent_query_count",
        "ineligible_query_count",
        "candidate_union_minimum",
    }
    missing = required - set(compact_receipt)
    if missing:
        raise ValueError(f"compact receipt misses strict scope fields {sorted(missing)}")
    if compact_receipt.get("status") != "PASS_COMPACT_GPU_EVIDENCE":
        raise ValueError("compact receipt status failed")
    if [str(value) for value in compact_receipt["parent_molecule_order"]] != parent_ids:
        raise ValueError("compact receipt parent order differs from exact N50 parent")
    receipt_widths = {
        str(key): int(value)
        for key, value in dict(compact_receipt["parent_candidate_widths"]).items()
    }
    if receipt_widths != parent_widths:
        raise ValueError("compact receipt parent widths differ from exact N50 parent")
    if eligible != evidence_ids:
        raise ValueError("compact receipt eligible order differs from rebound evidence")
    if len(eligible) != len(set(eligible)) or len(ineligible) != len(set(ineligible)):
        raise ValueError("compact receipt scope contains duplicate molecule ids")
    if set(eligible) & set(ineligible) or set(eligible) | set(ineligible) != set(parent_ids):
        raise ValueError("compact receipt scope does not partition the exact N50 parent")
    if eligible != [mid for mid in parent_ids if mid in set(eligible)]:
        raise ValueError("compact receipt eligible order differs from exact N50 parent")
    if ineligible != [mid for mid in parent_ids if mid in set(ineligible)]:
        raise ValueError("compact receipt ineligible order differs from exact N50 parent")
    if int(compact_receipt["query_count"]) != len(eligible):
        raise ValueError("compact receipt query_count differs from rebound evidence")
    if int(compact_receipt["parent_query_count"]) != len(parent_ids):
        raise ValueError("compact receipt parent_query_count differs from exact N50 parent")
    if int(compact_receipt["ineligible_query_count"]) != len(ineligible):
        raise ValueError("compact receipt ineligible_query_count differs from scope")
    if int(compact_receipt["candidate_union_minimum"]) != 25:
        raise ValueError("compact receipt candidate-union threshold differs")


def apply_portfolio(mode: str, parent: pd.DataFrame, public_neural: pd.DataFrame | None = None,
                    retrained_neural: pd.DataFrame | None = None,
                    compact_evidence: pd.DataFrame | None = None,
                    compact_receipt: dict[str, Any] | None = None
                    ) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    if mode not in MODES:
        raise ValueError(mode)
    base, events, binding = _parent(parent), [], None
    if mode == "n50_control":
        output = base.copy()
        diagnostics = pd.DataFrame({"molecule_id": base.molecule_id, "changed": False,
                                    "rank1_changed": False, "event_count": 0,
                                    "retrained_weight": 0.5})
    elif mode in {"n40_publiclean", "n60_retrainedlean"}:
        if public_neural is None or retrained_neural is None:
            raise ValueError("neural frames required")
        output, events, diagnostics = _neural_policy(
            base, public_neural, retrained_neural, RETRAINED_WEIGHT[mode])
    else:
        if compact_evidence is None or compact_receipt is None:
            raise ValueError("compact evidence and its exact receipt are required")
        evidence, binding = rebind_compact_to_parent(base, compact_evidence)
        # A fresh scorer receipt is the authority for scope and parent binding.
        # Rebinding must be complete; an older receipt/evidence pair is rejected.
        if binding.get("skipped_incomplete_query_count"):
            raise ValueError("compact receipt is not complete for this exact parent")
        _validate_compact_scope(base, evidence, compact_receipt)
        output, inner, diagnostics = midx.apply_policy_frame(
            base, evidence, MIDX_MODE[mode], compact_receipt)
        events = list(inner.get("events", []))
    if output.molecule_id.tolist() != base.molecule_id.tolist():
        raise ValueError("molecule order changed")
    top1 = output.smiles.str.split(";").str[0]
    old_top1 = base.smiles.str.split(";").str[0]
    if not top1.equals(old_top1):
        raise ValueError("rank one changed")
    changed = int(output.smiles.ne(base.smiles).sum())
    receipt = {"schema": "casmi.neural480.portfolio-policy.v1",
               "status": "PASS_NEURAL480_PORTFOLIO_POLICY", "mode": mode,
               "rows": len(output), "changed_rows": changed, "changed_top1": 0,
               "rank1_immutable": True,
               "candidate_set_policy": ("one_for_one_rank25_only" if mode == "n50_moderate_tail"
                                        else "preserve_exact_parent_candidate_set"),
               "retrained_weight": RETRAINED_WEIGHT[mode],
               "public_weight": 1-RETRAINED_WEIGHT[mode], "event_count": len(events),
               "identity_binding": binding, "events": events}
    return output, receipt, diagnostics


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    os.close(fd); stage = Path(name)
    try:
        frame.to_csv(stage, index=False); os.replace(stage, path)
    finally:
        if stage.exists(): stage.unlink()


def run_policy(*, mode: str, parent_path: Path, public_neural_path: Path | None,
               retrained_neural_path: Path | None, compact_evidence_path: Path | None,
               compact_receipt_path: Path | None, output_path: Path, receipt_path: Path,
               diagnostics_path: Path) -> dict[str, Any]:
    parent_bytes = parent_path.read_bytes()
    parent = pd.read_csv(parent_path, dtype=str, keep_default_na=False)
    public = pd.read_parquet(public_neural_path) if public_neural_path else None
    retrained = pd.read_parquet(retrained_neural_path) if retrained_neural_path else None
    compact = pd.read_parquet(compact_evidence_path) if compact_evidence_path else None
    compact_receipt_sha = None
    compact_evidence_sha = None
    compact_receipt_verified = False
    compact_receipt = None
    if compact_receipt_path:
        compact_receipt = json.loads(compact_receipt_path.read_text(encoding="utf-8"))
        if compact_receipt.get("status") != "PASS_COMPACT_GPU_EVIDENCE":
            raise ValueError("compact receipt failed")
        parent_sha = hashlib.sha256(parent_bytes).hexdigest()
        if compact_receipt.get("input_hashes_sha256", {}).get("parent") != parent_sha:
            raise ValueError("compact receipt parent hash differs from exact N50 parent")
        if compact_evidence_path is None:
            raise ValueError("compact receipt was provided without compact evidence")
        compact_evidence_sha = sha256_file(compact_evidence_path)
        if compact_receipt.get("output_sha256") != compact_evidence_sha:
            raise ValueError("compact receipt output hash differs from evidence")
        compact_receipt_sha = sha256_file(compact_receipt_path)
        compact_receipt_verified = True
    output, receipt, diagnostics = apply_portfolio(
        mode, parent, public_neural=public, retrained_neural=retrained,
        compact_evidence=compact, compact_receipt=compact_receipt)
    if mode == "n50_control":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent_path, output_path)
    else:
        _write_frame(output, output_path)
    _write_frame(diagnostics, diagnostics_path)
    receipt.update({"parent_sha256": hashlib.sha256(parent_bytes).hexdigest(),
                    "output_sha256": sha256_file(output_path),
                    "public_neural_sha256": sha256_file(public_neural_path) if public_neural_path else None,
                    "retrained_neural_sha256": sha256_file(retrained_neural_path) if retrained_neural_path else None,
                    "compact_evidence_sha256": compact_evidence_sha,
                    "compact_receipt_sha256": compact_receipt_sha,
                    "compact_receipt_verified": compact_receipt_verified,
                    "compact_parent_binding_sha256": (
                        compact_receipt.get("input_hashes_sha256", {}).get("parent")
                        if compact_receipt else None
                    ),
                    "compact_evidence_binding_sha256": (
                        compact_receipt.get("output_sha256") if compact_receipt else None
                    ),
                    "diagnostics_sha256": sha256_file(diagnostics_path)})
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--public-neural", type=Path)
    parser.add_argument("--retrained-neural", type=Path)
    parser.add_argument("--compact-evidence", type=Path)
    parser.add_argument("--compact-receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_policy(mode=args.mode, parent_path=args.parent,
                         public_neural_path=args.public_neural,
                         retrained_neural_path=args.retrained_neural,
                         compact_evidence_path=args.compact_evidence,
                         compact_receipt_path=args.compact_receipt,
                         output_path=args.output, receipt_path=args.receipt,
                         diagnostics_path=args.diagnostics)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Apply conservative portfolio policies to compact CASMI evidence.

The compact scorer is the authority for official metric identities.  This
module deliberately performs no RDKit identity calculation and no model
inference.  Parent candidates are bound to compact evidence by their unique,
contiguous ``anchor_rank`` values; original parent SMILES strings are retained
when an anchor is reordered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MODES = (
    "public_unanimous",
    "formula_safe_dual",
    "source2_dual",
    "elite_borda20",
    "moderate_tail",
)

TAIL_MODES = frozenset({"moderate_tail"})

ADJACENT_MODES = frozenset({
    "public_unanimous",
    "formula_safe_dual",
    "source2_dual",
    "elite_borda20",
})

TAIL_PROFILES = {
    "moderate": {
        "maximum_c02_rank": 12,
        "maximum_v4_rank": 40,
        "maximum_rrf60_rank": 8,
    },
}

REQUIRED_EVIDENCE_COLUMNS = {
    "molecule_id",
    "official_metric_identity",
    "output_smiles",
    "anchor_rank",
    "molecular_formula",
    "mass_formula_within_12ppm",
    "fiddle_formula_rank",
    "formula_rank1_agreement",
    "c02_rank",
    "v4_rank",
    "c02_v4_rrf60_rank",
    "public_spectral_rank",
    "public_gate_selected",
    "source_count",
}

INTEGER_COLUMNS = (
    "anchor_rank",
    "fiddle_formula_rank",
    "c02_rank",
    "v4_rank",
    "c02_v4_rrf60_rank",
    "public_spectral_rank",
    "source_count",
)

BOOLEAN_COLUMNS = (
    "mass_formula_within_12ppm",
    "formula_rank1_agreement",
    "public_gate_selected",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_bool(value: Any, *, column: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value in (0.0, 1.0):
        return bool(int(value))
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"{column} contains a non-boolean value: {value!r}")


def _normalize_parent(parent: pd.DataFrame) -> pd.DataFrame:
    if list(parent.columns) != ["molecule_id", "smiles"]:
        raise ValueError("parent columns must be exactly ['molecule_id', 'smiles']")
    result = parent.copy()
    if result[["molecule_id", "smiles"]].isna().any().any():
        raise ValueError("parent molecule_id and smiles values must be non-null")
    result["molecule_id"] = result.molecule_id.astype(str)
    result["smiles"] = result.smiles.astype(str)
    if result.molecule_id.eq("").any() or not result.molecule_id.is_unique:
        raise ValueError("parent molecule_id values must be non-empty and unique")
    for row in result.itertuples(index=False):
        tokens = str(row.smiles).split(";")
        if not 1 <= len(tokens) <= 25 or any(not token for token in tokens):
            raise ValueError(f"invalid parent candidate list for {row.molecule_id}")
    return result


def _normalize_evidence(evidence: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_EVIDENCE_COLUMNS - set(evidence.columns)
    if missing:
        raise ValueError(f"compact evidence misses {sorted(missing)}")
    result = evidence.copy()
    for column in (
        "molecule_id",
        "official_metric_identity",
        "output_smiles",
        "molecular_formula",
    ):
        if result[column].isna().any():
            raise ValueError(f"compact evidence contains null {column}")
        result[column] = result[column].astype(str)
    if result.molecule_id.eq("").any() or result.official_metric_identity.eq("").any():
        raise ValueError("compact evidence contains a blank query or identity")
    if result.output_smiles.eq("").any() or result.output_smiles.str.contains(";", regex=False).any():
        raise ValueError("compact output_smiles must contain one non-empty candidate")
    for column in INTEGER_COLUMNS:
        numeric = pd.to_numeric(result[column], errors="coerce")
        if (
            numeric.isna().any()
            or not np.isfinite(numeric.to_numpy(dtype=float)).all()
            or not np.equal(numeric, np.floor(numeric)).all()
        ):
            raise ValueError(f"{column} must contain finite integers")
        if numeric.lt(0).any():
            raise ValueError(f"{column} must be non-negative")
        result[column] = numeric.astype(np.int64)
    for column in BOOLEAN_COLUMNS:
        result[column] = [
            _parse_bool(value, column=column) for value in result[column].tolist()
        ]
    if result.duplicated(["molecule_id", "official_metric_identity"]).any():
        raise ValueError("compact evidence contains duplicate official identities")
    return result


def _validate_scope(
    parent_ids: list[str],
    parent_widths: dict[str, int],
    evidence_ids: list[str],
    compact_scope: dict[str, Any] | None,
) -> dict[str, Any]:
    parent_set = set(parent_ids)
    evidence_set = set(evidence_ids)
    if len(evidence_ids) != len(evidence_set):
        raise ValueError("compact evidence query order contains duplicates")
    unknown = evidence_set - parent_set
    if unknown:
        raise ValueError(f"compact evidence contains unknown queries: {sorted(unknown)}")

    if compact_scope is None:
        return {
            "source": "inferred_from_evidence",
            "parent_query_count": len(parent_ids),
            "eligible_query_count": len(evidence_ids),
            "ineligible_query_count": len(parent_set - evidence_set),
            "eligible_molecule_ids": evidence_ids,
            "ineligible_molecule_ids": [mid for mid in parent_ids if mid not in evidence_set],
        }

    if compact_scope.get("status") != "PASS_COMPACT_GPU_EVIDENCE":
        raise ValueError("compact receipt status is not PASS_COMPACT_GPU_EVIDENCE")
    required = {
        "parent_molecule_order",
        "parent_candidate_widths",
        "eligible_molecule_ids",
        "ineligible_molecule_ids",
        "query_count",
        "parent_query_count",
        "ineligible_query_count",
        "candidate_union_minimum",
    }
    missing = required - set(compact_scope)
    if missing:
        raise ValueError(f"compact receipt misses {sorted(missing)}")
    receipt_parent = [str(value) for value in compact_scope["parent_molecule_order"]]
    eligible = [str(value) for value in compact_scope["eligible_molecule_ids"]]
    ineligible = [str(value) for value in compact_scope["ineligible_molecule_ids"]]
    if receipt_parent != parent_ids:
        raise ValueError("compact receipt parent order differs from parent frame")
    if len(eligible) != len(set(eligible)) or len(ineligible) != len(set(ineligible)):
        raise ValueError("compact receipt query lists contain duplicates")
    if set(eligible) & set(ineligible):
        raise ValueError("compact eligible and ineligible scopes overlap")
    if set(eligible) | set(ineligible) != parent_set:
        raise ValueError("compact receipt does not cover the complete parent scope")
    if set(eligible) != evidence_set:
        raise ValueError("compact receipt eligible scope differs from evidence")
    if eligible != evidence_ids:
        raise ValueError("compact receipt eligible order differs from evidence")
    expected_ineligible = [mid for mid in parent_ids if mid not in evidence_set]
    if ineligible != expected_ineligible:
        raise ValueError("compact receipt ineligible order differs from parent")
    if int(compact_scope["query_count"]) != len(eligible):
        raise ValueError("compact receipt query_count is inconsistent")
    if int(compact_scope["parent_query_count"]) != len(parent_ids):
        raise ValueError("compact receipt parent_query_count is inconsistent")
    if int(compact_scope["ineligible_query_count"]) != len(ineligible):
        raise ValueError("compact receipt ineligible_query_count is inconsistent")
    receipt_widths = {
        str(key): int(value)
        for key, value in dict(compact_scope["parent_candidate_widths"]).items()
    }
    if receipt_widths != parent_widths:
        raise ValueError("compact receipt parent candidate widths differ")
    if int(compact_scope["candidate_union_minimum"]) != 25:
        raise ValueError("compact receipt candidate-union threshold differs")
    return {
        "source": "verified_compact_receipt",
        "parent_query_count": len(parent_ids),
        "eligible_query_count": len(eligible),
        "ineligible_query_count": len(ineligible),
        "eligible_molecule_ids": eligible,
        "ineligible_molecule_ids": ineligible,
    }


def _bind_group(parent_smiles: str, group: pd.DataFrame) -> tuple[list[str], dict[str, str], pd.DataFrame]:
    tokens = str(parent_smiles).split(";")
    anchors = group[group.anchor_rank.gt(0)].sort_values("anchor_rank", kind="stable")
    ranks = anchors.anchor_rank.astype(int).tolist()
    if ranks != list(range(1, len(tokens) + 1)):
        raise ValueError("parent candidates do not map one-to-one to compact anchor ranks")
    identities = anchors.official_metric_identity.astype(str).tolist()
    if len(identities) != len(set(identities)):
        raise ValueError("parent candidates do not map to unique official identities")
    render = dict(zip(identities, tokens, strict=True))
    for row in group[group.anchor_rank.eq(0)].itertuples(index=False):
        render[str(row.official_metric_identity)] = str(row.output_smiles)
    indexed = group.set_index("official_metric_identity", drop=False)
    if not indexed.index.is_unique:
        raise ValueError("compact official identities are not unique within a query")
    return identities, render, indexed


def _rank_better(lower: pd.Series, upper: pd.Series, column: str) -> bool:
    lower_rank = int(lower[column])
    upper_rank = int(upper[column])
    return lower_rank > 0 and (upper_rank <= 0 or lower_rank < upper_rank)


def _formula_safe(row: pd.Series) -> bool:
    return bool(row.mass_formula_within_12ppm) and int(row.fiddle_formula_rank) == 1


def _event(policy: str, upper_rank: int, lower_rank: int, upper: str, lower: str) -> dict[str, Any]:
    return {
        "policy": policy,
        "action": "adjacent_swap",
        "upper_rank_before": int(upper_rank),
        "lower_rank_before": int(lower_rank),
        "demoted_identity": str(upper),
        "promoted_identity": str(lower),
    }


def _public_non_regression(lower: pd.Series, upper: pd.Series) -> bool:
    """Do not discard positive public evidence for missing or worse evidence."""

    upper_rank = int(upper.public_spectral_rank)
    lower_rank = int(lower.public_spectral_rank)
    return upper_rank <= 0 or (0 < lower_rank <= upper_rank)


def _adjacent_policy(
    mode: str,
    order: list[str],
    indexed: pd.DataFrame,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Make at most one mode-qualified adjacent swap in ranks 2--10."""

    if mode not in ADJACENT_MODES:
        raise ValueError(f"unknown adjacent mode {mode!r}")

    result = list(order)
    for upper_index in range(1, min(9, len(result) - 1)):
        upper_identity = result[upper_index]
        lower_identity = result[upper_index + 1]
        upper = indexed.loc[upper_identity]
        lower = indexed.loc[lower_identity]
        same_formula = (
            bool(str(upper.molecular_formula))
            and str(upper.molecular_formula) == str(lower.molecular_formula)
        )
        dual_improvement = all(
            _rank_better(lower, upper, column) for column in ("c02_rank", "v4_rank")
        )
        if mode == "public_unanimous":
            qualified = dual_improvement and _rank_better(
                lower, upper, "public_spectral_rank"
            )
        elif mode == "formula_safe_dual":
            qualified = (
                dual_improvement
                and _formula_safe(lower)
                and _public_non_regression(lower, upper)
            )
        elif mode == "source2_dual":
            qualified = (
                dual_improvement
                and int(lower.source_count) >= 2
                and _public_non_regression(lower, upper)
            )
        else:
            qualified = (
                dual_improvement
                and int(lower.c02_rank) + int(lower.v4_rank) <= 20
                and _public_non_regression(lower, upper)
            )
        if same_formula and qualified:
            result[upper_index], result[upper_index + 1] = lower_identity, upper_identity
            return result, [
                _event(
                    mode,
                    upper_index + 1,
                    upper_index + 2,
                    upper_identity,
                    lower_identity,
                )
            ]
    return result, []


def _tail_recall25(
    order: list[str], indexed: pd.DataFrame, profile: str
) -> tuple[list[str], list[dict[str, Any]]]:
    """Admit one formula-safe outsider at rank 25 under a dual-model gate."""

    if profile not in TAIL_PROFILES:
        raise ValueError(f"unknown tail profile {profile!r}")
    result = list(order)
    if len(result) < 25:
        return result, []
    incumbent_identity = result[24]
    incumbent = indexed.loc[incumbent_identity]
    incumbent_formula = str(incumbent.molecular_formula)
    thresholds = TAIL_PROFILES[profile]
    outsiders = indexed[indexed.anchor_rank.eq(0)].copy()
    eligible: list[pd.Series] = []
    for _, candidate in outsiders.iterrows():
        candidate_formula = str(candidate.molecular_formula)
        rrf_improvement = int(incumbent.c02_v4_rrf60_rank) - int(
            candidate.c02_v4_rrf60_rank
        )
        if not (
            bool(incumbent_formula)
            and candidate_formula == incumbent_formula
            and _formula_safe(candidate)
            and int(candidate.source_count) >= 2
            and 0 < int(candidate.c02_rank) <= thresholds["maximum_c02_rank"]
            and 0 < int(candidate.v4_rank) <= thresholds["maximum_v4_rank"]
            and 0 < int(candidate.c02_v4_rrf60_rank)
            <= thresholds["maximum_rrf60_rank"]
            and _rank_better(candidate, incumbent, "c02_rank")
            and _rank_better(candidate, incumbent, "v4_rank")
            and _rank_better(candidate, incumbent, "c02_v4_rrf60_rank")
            and rrf_improvement >= 20
        ):
            continue
        eligible.append(candidate)
    if not eligible:
        return result, []
    eligible.sort(
        key=lambda row: (
            int(row.c02_v4_rrf60_rank),
            int(row.c02_rank) + int(row.v4_rank),
            int(row.c02_rank),
            int(row.v4_rank),
            -int(row.source_count),
            str(row.official_metric_identity),
        )
    )
    winner = eligible[0]
    winner_identity = str(winner.official_metric_identity)
    result[24] = winner_identity
    return result, [{
        "policy": f"{profile}_tail",
        "action": "replace_rank25",
        "rank": 25,
        "removed_identity": incumbent_identity,
        "admitted_identity": winner_identity,
        "molecular_formula": incumbent_formula,
        "incumbent_c02_rank": int(incumbent.c02_rank),
        "admitted_c02_rank": int(winner.c02_rank),
        "incumbent_v4_rank": int(incumbent.v4_rank),
        "admitted_v4_rank": int(winner.v4_rank),
        "incumbent_rrf60_rank": int(incumbent.c02_v4_rrf60_rank),
        "admitted_rrf60_rank": int(winner.c02_v4_rrf60_rank),
        "rrf60_rank_improvement": int(incumbent.c02_v4_rrf60_rank)
        - int(winner.c02_v4_rrf60_rank),
    }]


def _apply_mode(
    mode: str, order: list[str], indexed: pd.DataFrame
) -> tuple[list[str], list[dict[str, Any]]]:
    if mode in ADJACENT_MODES:
        return _adjacent_policy(mode, order, indexed)
    if mode == "moderate_tail":
        return _tail_recall25(order, indexed, "moderate")
    raise ValueError(f"unknown mode {mode!r}")


def _validate_transition(
    *,
    mode: str,
    molecule_id: str,
    parent_order: list[str],
    new_order: list[str],
    events: list[dict[str, Any]],
    indexed: pd.DataFrame,
) -> tuple[set[str], set[str]]:
    """Validate identity-set exceptions by replaying the declared events."""

    parent_set = set(parent_order)
    new_set = set(new_order)
    additions = new_set - parent_set
    removals = parent_set - new_set
    tail_capable = mode in TAIL_MODES
    maximum_adjacent = int(mode in ADJACENT_MODES)
    maximum_tail = int(tail_capable)
    adjacent_events = [event for event in events if event.get("action") == "adjacent_swap"]
    tail_events = [event for event in events if event.get("action") == "replace_rank25"]
    unknown_actions = [
        event.get("action")
        for event in events
        if event.get("action") not in {"adjacent_swap", "replace_rank25"}
    ]
    if unknown_actions:
        raise ValueError(f"{mode} declared unknown actions for {molecule_id}")
    if len(adjacent_events) > maximum_adjacent:
        raise ValueError(f"{mode} exceeded its adjacent-swap limit for {molecule_id}")
    if len(tail_events) > maximum_tail:
        raise ValueError(f"{mode} exceeded its rank-25 replacement limit for {molecule_id}")
    if not tail_capable and (additions or removals):
        raise ValueError(f"{mode} changed the parent candidate set for {molecule_id}")
    if tail_capable:
        if len(additions) > 1 or len(removals) > 1 or len(additions) != len(removals):
            raise ValueError(f"{mode} exceeded its one-for-one rank-25 replacement limit")
        if bool(additions) != bool(tail_events):
            raise ValueError(f"{mode} candidate-set change lacks one rank-25 event")

    replay = list(parent_order)
    for event in events:
        if event["action"] == "adjacent_swap":
            if event.get("policy") != mode:
                raise ValueError(f"{mode} declared an adjacent swap for another policy")
            upper_rank = int(event.get("upper_rank_before", 0))
            lower_rank = int(event.get("lower_rank_before", 0))
            if not (2 <= upper_rank < lower_rank <= 10 and lower_rank == upper_rank + 1):
                raise ValueError(f"{mode} declared an out-of-scope adjacent swap")
            upper_index = upper_rank - 1
            lower_index = lower_rank - 1
            if (
                replay[upper_index] != str(event.get("demoted_identity"))
                or replay[lower_index] != str(event.get("promoted_identity"))
            ):
                raise ValueError(f"{mode} adjacent-swap identities do not bind")
            replay[upper_index], replay[lower_index] = (
                replay[lower_index],
                replay[upper_index],
            )
            continue

        if int(event.get("rank", 0)) != 25 or len(replay) < 25:
            raise ValueError(f"{mode} declared an invalid rank-25 replacement")
        removed = str(event.get("removed_identity"))
        admitted = str(event.get("admitted_identity"))
        if replay[24] != removed or admitted in replay:
            raise ValueError(f"{mode} rank-25 identities do not bind")
        if int(indexed.loc[admitted].anchor_rank) != 0:
            raise ValueError(f"{mode} admitted an identity that is not an outsider")
        replay[24] = admitted

    if replay != new_order:
        raise ValueError(f"{mode} output differs from its declared events for {molecule_id}")
    if additions:
        event = tail_events[0]
        if additions != {str(event["admitted_identity"])}:
            raise ValueError(f"{mode} admitted identity differs from candidate-set delta")
        if removals != {str(event["removed_identity"])}:
            raise ValueError(f"{mode} removed identity differs from candidate-set delta")
        if parent_order[24] not in removals or new_order[24] not in additions:
            raise ValueError(f"{mode} candidate-set exception is not confined to rank 25")
    return additions, removals


def apply_policy_frame(
    parent: pd.DataFrame,
    compact_evidence: pd.DataFrame,
    mode: str,
    compact_scope: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Apply one policy and return output, receipt, and per-query diagnostics."""

    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    parent_frame = _normalize_parent(parent)
    evidence = _normalize_evidence(compact_evidence)
    evidence_query_order = list(dict.fromkeys(evidence.molecule_id.astype(str).tolist()))
    parent_widths = {
        str(row.molecule_id): len(str(row.smiles).split(";"))
        for row in parent_frame.itertuples(index=False)
    }
    scope = _validate_scope(
        parent_frame.molecule_id.tolist(), parent_widths, evidence_query_order, compact_scope
    )
    groups = {
        str(molecule_id): group.copy()
        for molecule_id, group in evidence.groupby("molecule_id", sort=False)
    }

    output_rows: list[tuple[str, str]] = []
    diagnostics: list[dict[str, Any]] = []
    changed_rows = changed_top1 = additions_total = removals_total = 0

    for row in parent_frame.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        parent_tokens = str(row.smiles).split(";")
        group = groups.get(molecule_id)
        if group is None:
            output_rows.append((molecule_id, str(row.smiles)))
            diagnostics.append({
                "molecule_id": molecule_id,
                "mode": mode,
                "compact_eligible": False,
                "changed": False,
                "rank1_changed": False,
                "candidate_set_preserved": True,
                "candidate_additions": 0,
                "candidate_removals": 0,
                "adjacent_swaps": 0,
                "reason": "no_compact_evidence",
                "events_json": "[]",
            })
            continue

        parent_order, render, indexed = _bind_group(str(row.smiles), group)
        new_order, events = _apply_mode(mode, parent_order, indexed)
        if len(new_order) != len(parent_order) or len(new_order) != len(set(new_order)):
            raise ValueError(f"{mode} returned an invalid identity list for {molecule_id}")
        if new_order[0] != parent_order[0]:
            raise ValueError(f"{mode} changed immutable rank 1 for {molecule_id}")
        if any(identity not in render for identity in new_order):
            raise ValueError(f"{mode} returned an unbound identity for {molecule_id}")

        additions, removals = _validate_transition(
            mode=mode,
            molecule_id=molecule_id,
            parent_order=parent_order,
            new_order=new_order,
            events=events,
            indexed=indexed,
        )

        new_tokens = [render[identity] for identity in new_order]
        if len(new_tokens) != len(parent_tokens):
            raise ValueError("policy changed submission width")
        changed = new_order != parent_order
        rank1_changed = new_order[0] != parent_order[0]
        changed_rows += int(changed)
        changed_top1 += int(rank1_changed)
        additions_total += len(additions)
        removals_total += len(removals)
        output_rows.append((molecule_id, ";".join(new_tokens)))
        diagnostics.append({
            "molecule_id": molecule_id,
            "mode": mode,
            "compact_eligible": True,
            "changed": bool(changed),
            "rank1_changed": bool(rank1_changed),
            "candidate_set_preserved": not bool(additions or removals),
            "candidate_additions": len(additions),
            "candidate_removals": len(removals),
            "adjacent_swaps": sum(event["action"] == "adjacent_swap" for event in events),
            "reason": events[0]["policy"] if events else "no_policy_action",
            "events_json": json.dumps(events, sort_keys=True, separators=(",", ":")),
        })

    output = pd.DataFrame(output_rows, columns=["molecule_id", "smiles"])
    diagnostic_frame = pd.DataFrame(diagnostics)
    if output.molecule_id.tolist() != parent_frame.molecule_id.tolist():
        raise ValueError("policy changed parent query order")
    if changed_top1:
        raise ValueError("rank-1 immutability audit failed")
    tail_profile = "moderate" if mode == "moderate_tail" else None
    tail_gate = None
    if tail_profile is not None:
        tail_gate = {
            "outsider_anchor_rank": 0,
            "replacement_rank": 25,
            "same_formula_as_rank25_incumbent": True,
            "mass_formula_within_12ppm": True,
            "fiddle_formula_rank": 1,
            "minimum_source_count": 2,
            "candidate_must_beat_incumbent_in": [
                "c02_rank",
                "v4_rank",
                "c02_v4_rrf60_rank",
            ],
            "minimum_rrf60_rank_improvement": 20,
            **TAIL_PROFILES[tail_profile],
        }
    adjacent_gate = None
    if mode in ADJACENT_MODES:
        adjacent_gate = {
            "same_molecular_formula": True,
            "upper_rank_minimum": 2,
            "upper_rank_maximum": 9,
            "lower_must_improve": ["c02_rank", "v4_rank"],
            "maximum_swaps_per_query": 1,
            "public_rule": (
                "strict_improvement_with_positive_lower_rank"
                if mode == "public_unanimous" else "non_regression"
            ),
            "formula_safe_lower": bool(mode == "formula_safe_dual"),
            "minimum_lower_source_count": 2 if mode == "source2_dual" else None,
            "maximum_lower_c02_v4_rank_sum": 20 if mode == "elite_borda20" else None,
        }

    receipt = {
        "status": "PASS_MIDX_PORTFOLIO_POLICY",
        "mode": mode,
        "rows": len(output),
        "evidence_rows": len(evidence),
        "evidence_query_count": len(groups),
        "changed_rows": int(changed_rows),
        "unchanged_rows": int(len(output) - changed_rows),
        "changed_top1": int(changed_top1),
        "rank1_immutable": True,
        "candidate_additions": int(additions_total),
        "candidate_removals": int(removals_total),
        "candidate_set_preserved": bool(additions_total == 0 and removals_total == 0),
        "candidate_set_rule": (
            "one_for_one_rank25_only" if mode in TAIL_MODES
            else "preserve_exact_official_identity_set"
        ),
        "tail_capable_one_for_one_rank25_exception": bool(mode in TAIL_MODES),
        "maximum_adjacent_swaps_per_query": int(mode in ADJACENT_MODES),
        "maximum_rank25_replacements_per_query": int(mode in TAIL_MODES),
        "adjacent_gate": adjacent_gate,
        "tail_profile": tail_profile,
        "tail_gate": tail_gate,
        "compact_scope": scope,
        "identity_authority": "compact_gpu_scorer.official_metric_identity",
        "rdkit_identity_computation": False,
    }
    return output, receipt, diagnostic_frame


def _write_diagnostics(frame: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def apply_files(
    *,
    mode: str,
    parent_path: Path,
    compact_path: Path,
    output_path: Path,
    receipt_path: Path,
    diagnostics_path: Path,
    compact_receipt_path: Path | None = None,
) -> dict[str, Any]:
    if compact_receipt_path is None:
        raise ValueError("compact receipt is required for file execution")
    parent_bytes = parent_path.read_bytes()
    parent = pd.read_csv(parent_path, dtype=str, keep_default_na=False)
    evidence = pd.read_parquet(compact_path)
    compact_receipt_bytes = compact_receipt_path.read_bytes()
    compact_scope = json.loads(compact_receipt_bytes.decode("utf-8"))
    parent_sha = hashlib.sha256(parent_bytes).hexdigest()
    compact_sha = sha256_file(compact_path)
    bound_parent_sha = compact_scope.get("input_hashes_sha256", {}).get("parent")
    if bound_parent_sha != parent_sha:
        raise ValueError("compact receipt parent hash differs")
    if compact_scope.get("output_sha256") != compact_sha:
        raise ValueError("compact receipt output hash differs")
    output, receipt, diagnostics = apply_policy_frame(parent, evidence, mode, compact_scope)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    output_stage = output_path.with_name(output_path.name + ".stage.csv")
    diagnostics_stage = diagnostics_path.with_name(
        diagnostics_path.stem + ".stage" + diagnostics_path.suffix
    )
    receipt_stage = receipt_path.with_name(receipt_path.name + ".stage.json")
    staged = (output_stage, diagnostics_stage, receipt_stage)
    try:
        if receipt["changed_rows"] == 0:
            output_stage.write_bytes(parent_bytes)
            fallback_bytes_preserved = True
        else:
            output.to_csv(output_stage, index=False)
            roundtrip = pd.read_csv(output_stage, dtype=str, keep_default_na=False)
            if not roundtrip.equals(output):
                raise ValueError("submission CSV round trip changed policy output")
            fallback_bytes_preserved = False
        _write_diagnostics(diagnostics, diagnostics_stage)
        receipt.update({
            "parent_sha256": parent_sha,
            "compact_sha256": compact_sha,
            "compact_receipt_sha256": hashlib.sha256(compact_receipt_bytes).hexdigest(),
            "compact_receipt_verified": True,
            "submission_sha256": sha256_file(output_stage),
            "diagnostics_sha256": sha256_file(diagnostics_stage),
            "fallback_parent_bytes_preserved": bool(fallback_bytes_preserved),
        })
        receipt_stage.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        diagnostics_stage.replace(diagnostics_path)
        receipt_stage.replace(receipt_path)
        output_stage.replace(output_path)
    except BaseException:
        output_path.write_bytes(parent_bytes)
        for path in staged:
            path.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        diagnostics_path.unlink(missing_ok=True)
        raise
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--compact-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    receipt = apply_files(
        mode=args.mode,
        parent_path=args.parent,
        compact_path=args.compact,
        compact_receipt_path=args.compact_receipt,
        output_path=args.output,
        receipt_path=args.receipt,
        diagnostics_path=args.diagnostics,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Evaluate frozen on-demand agreements, exact permutation nulls and .531 rescues."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "runtime"))
from run import canonical, digest

PANELS = {"rypar": ("exp03/panel", "exp03/base531/results"),
          "ciead": ("exp03/panel/ciead", "exp03/base531/ciead/results"),
          "myco": ("exp07/myco_panel", "exp07/base531/results")}


def poisson_binomial(probabilities, observed):
    mass = np.array([1.0])
    for p in probabilities:
        mass = np.convolve(mass, [1 - p, p])
    return float(sum(probabilities)), float(mass[observed:].sum())


def historical(panel):
    path = ROOT / "exp01/results/novel" / f"{panel}_all_proposals.parquet"
    data = pd.read_parquet(path)
    data = data.loc[data.arm.eq("agreement")]
    assert data.molecule_id.is_unique
    return {qid: canonical(smiles) for qid, smiles in data[["molecule_id", "smiles"]].itertuples(index=False, name=None)}


def measure(rows, labels, history, predictions):
    n = len(rows)
    ids = {r["molecule_id"] for r in rows}
    assert n == len(ids)
    p = []
    correct_p = []
    counts = Counter()
    eligible = {r["molecule_id"] for r in rows if r["status"] != "no_protonated_scan"}
    historical_hits = {qid for qid in ids if history.get(qid) == labels[qid]}
    history_agreement = ids & history.keys()
    new_agreement = ids & predictions.keys()
    new_hits = {qid for qid in new_agreement if predictions[qid] == labels[qid]}
    assert sum(row["agreement"] for row in rows) == len(new_agreement)
    for r in rows:
        q = r["molecule_id"]
        key = labels[q]
        counts[r["status"]] += 1
        counts["truth_in_admitted_shortlist"] += any(candidate["key"] == key for candidate in
                                                   r["consensus_scores"] or r["selector_candidates"])
        counts["lotus_unique"] += r["lotus"] is not None
        counts["lotus_exact"] += r["lotus"] == key
        counts["ice_unique"] += r["ice"] is not None
        counts["ice_exact"] += r["ice"] == key
        counts["random_agreements_seed94219"] += r["null_agreement"]
        counts["random_correct_seed94219"] += r["null_agreement"] and r["lotus"] == key
        p.append(r["null_probability"])
        correct_p.append(r["null_probability"] if r["lotus"] == key else 0.0)
    expected, tail = poisson_binomial(p, len(new_agreement))
    correct_expected, correct_tail = poisson_binomial(correct_p, len(new_hits))
    return dict(queries=n, protonated=len(eligible), counts=dict(counts), direct=dict(agreements=len(new_agreement),
                 exact=len(new_hits), conditional_precision=len(new_hits) / len(new_agreement) if new_agreement else None),
                perm_null=dict(expected_agreements=expected, expected_correct=correct_expected,
                               tail_agreements=tail, tail_correct=correct_tail),
                historical=dict(agreements=len(history_agreement), exact=len(historical_hits),
                                agreements_on_protonated=len(history_agreement & eligible),
                                exact_on_protonated=len(historical_hits & eligible),
                                common_proposals=len(history_agreement & new_agreement),
                                common_same_key=sum(history[q] == predictions[q] for q in history_agreement & new_agreement),
                                hits_only_direct=len(new_hits - historical_hits),
                                hits_only_historical=len(historical_hits - new_hits)))


def ranked_base(path, expected_queries, query_hash):
    ranked = path / "replay_ranked.csv"
    audit_path = path / "replay_audit.json"
    if not ranked.exists() or not audit_path.exists():
        return None
    audit = json.loads(audit_path.read_bytes())
    assert audit["query_sha"] == query_hash and audit["final_sha"] == digest(ranked)
    data = pd.read_csv(ranked, dtype=str, keep_default_na=False)
    assert list(data) == ["molecule_id", "smiles"] and data.molecule_id.is_unique
    assert set(data.molecule_id) == expected_queries
    return {qid: [s.strip() for s in smiles.split(";") if s.strip()]
            for qid, smiles in data.itertuples(index=False, name=None)}


def overlay(base, predictions, labels, ids):
    counters = Counter()
    delta = []
    for q in sorted(ids):
        truth = labels[q]
        candidate = predictions.get(q)
        if candidate is None:
            delta.append(0.0)
            continue
        old = [canonical(smiles) for smiles in base[q][:25]]
        after = old if candidate in old else old[:24] + [candidate]
        old_rank = old.index(truth) + 1 if truth in old else 0
        new_rank = after.index(truth) + 1 if truth in after else 0
        counters["changes"] += old != after
        counters["rescued"] += old_rank == 0 and new_rank > 0
        counters["displaced_truth"] += old_rank > 0 and new_rank == 0
        counters["already_in_base_exact"] += candidate == truth and old_rank > 0
        delta.append((1 / new_rank if new_rank else 0) - (1 / old_rank if old_rank else 0))
    return dict(counters, delta_mrr25=float(np.mean(delta)))


def main():
    receipts = [HERE / "outputs" / panel / "predictions_manifest.json" for panel in PANELS]
    if not all(path.exists() for path in receipts):
        raise ValueError("Cannot open labels before all three blind predictions are frozen")
    result = {}
    combined_rows, combined_truth, combined_history, combined_predicted = [], {}, {}, {}
    for panel, (root_name, base_name) in PANELS.items():
        blind_dir, base_path = ROOT / root_name, ROOT / base_name
        out = HERE / "outputs" / panel
        stamp = json.loads((out / "predictions_manifest.json").read_bytes())
        assert digest(blind_dir / "blind/casmi_blind_panel.parquet") == stamp["query_sha256"]
        assert all(digest(out / name) == h for name, h in stamp["files"].items())
        rows = json.loads((out / "score_audit_blind.json").read_bytes())
        selector = json.loads((out / "selection_blind.json").read_bytes())
        for row in rows:
            row["selector_candidates"] = selector[row["molecule_id"]]["candidates"]
        predicted = {qid: canonical(s) for qid, s in
                     json.loads((out / "predictions_blind.json").read_bytes()).items()}
        truth = {label["molecule_id"]: label["truth_metric_key"] for label in json.loads((blind_dir / "labels.json").read_bytes())}
        assert set(truth) == {row["molecule_id"] for row in rows}
        history = historical(panel)
        assert not set(truth) & combined_truth.keys()
        combined_rows.extend(rows)
        combined_truth.update(truth)
        combined_history.update(history)
        combined_predicted.update(predicted)
        base = ranked_base(base_path, set(truth), stamp["query_sha256"])
        subclasses = {"raw": rows}
        qc_path = blind_dir / "label_qc.json"
        if qc_path.is_file():
            qc = json.loads(qc_path.read_bytes())
            excluded = {c["molecule_id"] for c in qc["exclude_from_sensitivity"]}
            subclasses["qc_sensitivity"] = [row for row in rows if row["molecule_id"] not in excluded]
        results = {}
        for name, cohort in subclasses.items():
            stats = measure(cohort, truth, history, predicted)
            ids = {r["molecule_id"] for r in cohort}
            stats.update(simulation_inputs=stamp["inputs"],
                         base_0531="pending" if base is None else
                         dict(direct=overlay(base, predicted, truth, ids),
                              historical=overlay(base, history, truth, ids)))
            results[name] = stats
        result[panel] = results
    result["combined_raw"] = measure(combined_rows, combined_truth, combined_history, combined_predicted)
    data = json.dumps(result, indent=2) + "\n"
    (HERE / "RESULTADOS.json").write_text(data, encoding="utf-8")
    print(data, end="")


if __name__ == "__main__":
    main()

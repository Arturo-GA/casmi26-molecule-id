"""Nominate mass-window candidates blindly and insert at rank two under a two-energy guard."""
import hashlib
import json
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from threadpoolctl import threadpool_limits

from catalog_trial import candidate_sets
from compare import ADDUCT_MASS, ci, identity, matched_donors, predict_structures, rank, reciprocal
from controls_compare import endpoints
from curate import CACHE, HERE, R80, R80_CACHE, save_json, sha
from features import center_angular_score, condition_pair

LABELS = ["genuine", "swapped", "popularity"]


def frozen():
    value = json.loads((HERE / "r84_freeze.json").read_bytes())
    assert all(sha(HERE / file) == digest for file, digest in value["sources"].items())
    return value


@lru_cache(maxsize=12000)
def exact_mass(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return float(CalcExactMolWt(mol)) if mol is not None else float("nan")


def observations():
    panel = json.loads((R80 / "panel.json").read_bytes())
    assert sha(R80_CACHE / "queries.parquet") == panel["queries"] and sha(R80_CACHE / "evaluation_only.csv") == panel["truth"]
    by_source = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["query", "source"]).set_index("query").source.to_dict()
    measured = defaultdict(list)
    for o in pq.read_table(R80_CACHE / "queries.parquet").to_pylist():
        measured[o["molecule_id"]].append(o)
    data, energies = {}, {}
    for q, rows in measured.items():
        p = condition_pair(rows)
        if p is not None:
            data[q] = p
            energies[q] = endpoints(rows)
    return data, energies, matched_donors(data, by_source)


def model():
    path = CACHE / "r83_v1/r83_model.npz"
    receipt = json.loads((HERE / "r83_receipt.json").read_bytes())
    assert sha(path) == receipt["model_sha"]
    with np.load(path, allow_pickle=False) as weights:
        out = [{k[len(name) + 1:]: weights[k] for k in weights.files if k.startswith(name + "_")} for name in ("low", "high")]
    return out, receipt["model_sha"]


def scoreable(choices, weights):
    return [predict_structures("r82", w, choices) for w in weights]


def scores(smis, predictors, energies, means):
    return np.stack([center_angular_score(np.stack([p[s] for s in smis]), e, m)
                     for p, e, m in zip(predictors, energies, means)], axis=1)


def prepare_catalog():
    freeze = frozen()
    data, ends, donors = observations()
    masses = {q: data[q][0] - ADDUCT_MASS["[M+H]+"] for q in donors}
    choices, key = candidate_sets(masses)
    weights, digest = model()
    predictors = scoreable(choices, weights)
    means = [w["mean"] for w in weights]
    by_query = {}
    for q, items in choices.items():
        entry = dict(neutral=masses[q], donor=donors[q], structures=items, keys=[key(s) for s in items])
        for label, query in [("genuine", q), ("swapped", donors[q])]:
            entry[label] = scores(items, predictors, ends[query], means).tolist() if items else []
        by_query[q] = entry
    output = CACHE / "r84_catalog.json"
    save_json(output, dict(protocol=freeze["sources"]["R84.txt"], model=digest, by_query=by_query))
    stats = dict(sha256=sha(output), paired=len(data), matched=len(donors), nonempty=sum(bool(v) for v in choices.values()),
                 unique_candidates=len({s for c in choices.values() for s in c}), model_sha=digest)
    save_json(HERE / "r84_catalog_lock.json", stats)
    print(json.dumps(stats), flush=True)


def decision(inside, candidate_scores, candidate_keys, original_keys):
    if inside is None or not len(candidate_scores):
        return None
    outer = np.asarray(candidate_scores)
    average = outer.mean(axis=1)
    best = int(np.argmax(average))
    if np.count_nonzero(np.abs(average - average[best]) <= 1e-7) != 1 or candidate_keys[best] in original_keys:
        return None
    leader = inside[0]
    if np.any(outer[best] <= leader) or average[best] - leader.mean() < .12 or average[best] <= inside.mean(axis=1).max():
        return None
    return best


def put_second(original, candidate):
    return (original[:1] + [candidate] + original[1:])[:25]


def seal_actions(base):
    lock = json.loads((HERE / "r84_catalog_lock.json").read_bytes())
    path = CACHE / "r84_catalog.json"
    assert sha(path) == lock["sha256"]
    nominations = json.loads(path.read_bytes())
    _, ends, donors = observations()
    weights, digest = model()
    assert nominations["model"] == digest and set(nominations["by_query"]) == set(donors)
    models = scoreable({q: base[q] for q in donors}, weights)
    means = [w["mean"] for w in weights]
    actions = {}
    for q, original in base.items():
        if q not in donors:
            continue
        entry = nominations["by_query"][q]
        lead = original[0]
        if not lead in models[0] or not np.isfinite(exact_mass(lead)) or abs(exact_mass(lead) - entry["neutral"]) > max(.003, 15e-6 * entry["neutral"]):
            continue
        assert entry["donor"] == donors[q]
        original_keys = set(map(identity, original))
        inner = [s for s in original if s in models[0]]
        action = {}
        for label, query in [("genuine", q), ("swapped", donors[q])]:
            matrix = scores(inner, models, ends[query], means)
            i = decision(matrix, entry[label], entry["keys"], original_keys)
            if i is not None:
                candidate = entry["structures"][i]
                assert identity(candidate) == entry["keys"][i]
                action[label] = candidate
        if "genuine" in action:
            first = next(i for i, k in enumerate(entry["keys"]) if k not in original_keys)
            action["popularity"] = entry["structures"][first]
        if action:
            actions[q] = action
    return actions


def evaluate(base_path):
    fr = frozen()
    lock = json.loads((base_path.parent / "r80_lock.json").read_bytes())
    build = json.loads((R80 / "build.json").read_bytes())
    assert lock["status"] == "BASELINE_LOCKED" and lock["prediction_sha"] == sha(base_path)
    assert all(build[k] == lock[k] for k in ("protocol", "observed", "mask_sha")) and build["source_sha"] == lock["source"]
    base = {q: [s.strip() for s in seq.split(";") if s.strip()] for q, seq in
            pd.read_csv(base_path, dtype=str).set_index("molecule_id").smiles.items()}
    assert len(base) == 500 and all(1 <= len(v) <= 25 for v in base.values())
    actions = seal_actions(base)
    seal = CACHE / "r84_actions.json"
    save_json(seal, dict(base=sha(base_path), sources=fr["sources"], actions=actions))
    truth = pd.read_csv(R80_CACHE / "evaluation_only.csv")
    rows = []
    for r in truth.itertuples(index=False):
        q = r.query
        original = list(map(identity, base[q]))
        reserve = not r.known_prior_scaffold and hashlib.sha256(f"R80|reserve|{r.scaffold}".encode()).digest()[0] < 128
        row = dict(query=q, source=r.source, scaffold=r.scaffold, reserve=reserve, base=rank(original, r.key))
        for label in LABELS:
            s = actions.get(q, {}).get(label)
            modified = put_second(original, identity(s)) if s is not None else original
            assert modified[0] == original[0] and (s is None or identity(s) not in original)
            row[label] = rank(modified, r.key)
            row["changed_" + label] = s is not None
        rows.append(row)
    frame = pd.DataFrame(rows)
    assert frame.reserve.sum() == 199 and len(frame) == 500
    def summarize(f):
        base_rr = reciprocal(f.base)
        genuine = reciprocal(f.genuine)
        report = dict(n=len(f), baseline_mrr25=float(base_rr.mean()), baseline_top1=int(f.base.eq(1).sum()))
        for arm in LABELS:
            rr = reciprocal(f[arm])
            diff = rr - base_rr
            report[arm] = dict(mrr25=float(rr.mean()), delta=float(diff.mean()), ci97_5=ci(diff, f.scaffold), changes=int(f["changed_" + arm].sum()),
                               top1=int(f[arm].eq(1).sum()), enters25=int(((rr > 0) & (base_rr == 0)).sum()),
                               drops25=int(((rr == 0) & (base_rr > 0)).sum()), improved=int((diff > 0).sum()), worse=int((diff < 0).sum()))
            assert report[arm]["top1"] == report["baseline_top1"]
            if arm != "genuine":
                report[arm]["genuine_minus_control"] = float((genuine - rr).mean())
                report[arm]["contrast_ci97_5"] = ci(genuine - rr, f.scaffold)
        return report
    report = dict(all=summarize(frame), reserve=summarize(frame[frame.reserve]), development=summarize(frame[~frame.reserve]),
                  by_source={s: summarize(g) for s, g in frame.groupby("source")},
                  reserve_by_source={s: summarize(g) for s, g in frame[frame.reserve].groupby("source")}, actions_sha=sha(seal), on_leaderboard=False)
    hold = report["reserve"]
    report["meets_threshold"] = bool(hold["genuine"]["delta"] >= .013 and hold["genuine"]["ci97_5"][0] > 0 and
                                     all(hold[k]["contrast_ci97_5"][0] > 0 for k in LABELS[1:]) and
                                     report["reserve_by_source"]["enveda-np-examples"]["genuine"]["delta"] >= 0)
    save_json(HERE / "r84_results.json", report)
    frame.to_csv(HERE / "r84_by_query.csv", index=False)
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:] == ["prepare"]:
            prepare_catalog()
        else:
            evaluate(R80_CACHE / "remote_v1/r80_blind_rankings.csv")

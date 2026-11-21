"""Seal blind interventions, then evaluate paired MRR@25 with scaffold-level uncertainty."""
import hashlib
import json
import math
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from curate import CACHE, HERE, R80, R80_CACHE, save_json, sha
from evaluate import formula, identity
from features import ADDUCTS, adduct_profile, center_angular_score, condition_pair, fingerprint, forward, log_probabilities

ADDUCT_MASS = dict(zip(ADDUCTS, [1.007276, 22.989218, 18.033823, 38.963158, -17.003289, -35.013854,
                                  -1.007276, 44.998201, 34.969402, -19.017841]))
MIN_GAIN = {"r81": math.log(2.), "r82": .12}


def matched_donors(observations, sources):
    strata = defaultdict(list)
    for query, (mass, evidence) in observations.items():
        count = len(evidence) if isinstance(evidence, tuple) else 1
        strata[(sources[query], count)].append((mass, query))
    donors = {}
    for rows in strata.values():
        blocks = []
        for mass, query in sorted(rows):
            if not blocks or len(blocks[-1]) >= 6 or mass - blocks[-1][0][0] > max(12., .05 * blocks[-1][0][0]):
                blocks.append([])
            blocks[-1].append((mass, query))
        for block in blocks:
            queries = sorted((q for _, q in block), key=lambda v: hashlib.sha256(("R8182|donor|" + v).encode()).digest())
            if len(queries) > 1:
                donors.update(zip(queries, queries[1:] + queries[:1]))
    assert set(donors) == set(donors.values()) and all(q != d for q, d in donors.items())
    return donors


def views_for(arm, blind_table, supported):
    rows = defaultdict(list)
    for obs in blind_table.to_pylist():
        rows[obs["molecule_id"]].append(obs)
    out = {}
    for q, values in rows.items():
        if arm == "r82":
            pair = condition_pair(values)
            if pair is not None:
                out[q] = pair
        else:
            profile = adduct_profile(values, supported)
            masses = [r["precursor_mz"] - ADDUCT_MASS[r["adduct"]] for r in values if r["adduct"] in ADDUCT_MASS]
            if profile and masses:
                out[q] = (float(np.median(masses)), profile)
    return out


def load_catalog():
    sys.path.append(str(HERE.parent / "r79_v589_candidate_audit"))
    from audit import load_pool
    pool = load_pool()
    blocked = json.loads((R80_CACHE / "mask.json").read_bytes())["train_only"]
    allowed = (pool.src.to_numpy() & 2 != 0) | (pool.pubchem_cid.to_numpy() > 0)
    return pool[allowed & ~pool.key.isin(set(blocked["raw"]) | set(blocked["keys"])) &
                ~pool.smiles.isin(blocked["smiles"])], set(blocked["keys"])


def other_candidates(original, mass, pool, blocked):
    lead = formula(original[0])
    neutral = mass - ADDUCT_MASS["[M+H]+"]
    tol = max(.003, 12.e-6 * neutral)
    lo = pool.mass.searchsorted(neutral - tol)
    hi = pool.mass.searchsorted(neutral + tol, side="right")
    local = pool.iloc[lo:hi]
    comparable = local[local.formula.eq(lead)].sort_values(["pop", "pid"], ascending=[False, True])
    seen = set(map(identity, original)) | blocked
    chosen = []
    for smi in comparable.smiles:
        key = identity(smi)
        if key is None or key in seen or fingerprint(smi) is None or formula(smi) != lead:
            continue
        seen.add(key)
        chosen.append(smi)
        if len(chosen) == 256:
            break
    return chosen


def predict_structures(arm, weights, choices):
    structures = sorted({smi for choices_for_query in choices.values() for smi in choices_for_query})
    output = {}
    for offset in range(0, len(structures), 256):
        entries = [(s, fingerprint(s)) for s in structures[offset:offset + 256]]
        entries = [(s, bits) for s, bits in entries if bits is not None]
        if not entries:
            continue
        pred = forward(weights, np.stack([bits for _, bits in entries]).astype(np.float32))
        if arm == "r81":
            pred = log_probabilities(pred, weights["supported"])
        output.update((s, value) for (s, _), value in zip(entries, pred))
    return output


def compared_indices(candidates, prediction, size):
    leader = candidates[0]
    if leader not in prediction or formula(leader) is None or identity(leader) is None:
        return []
    group, seen = [], set()
    for i, s in enumerate(candidates[:size]):
        key = identity(s)
        if s in prediction and key and key not in seen and formula(s) == formula(leader):
            group.append(i)
            seen.add(key)
    return group


def value(arm, model, molecules, observation, mean):
    pred = np.stack([model[s] for s in molecules])
    if arm == "r81":
        return pred[:, list(observation)].mean(axis=1)
    return center_angular_score(pred, observation, mean)


def promoted(original, ranks, scores, margin):
    if len(ranks) < 2:
        return original
    k = int(np.argmax(scores))
    if k == 0 or scores[k] - scores[0] < margin:
        return original
    i = ranks[k]
    return [original[i]] + original[:i] + original[i + 1:]


def proposed(candidates, outside, donor_values, in_values):
    if len(outside) < 2 or not len(in_values):
        return candidates
    order = np.argsort(-donor_values, kind="stable")
    best, other = order[:2]
    if donor_values[best] - max(in_values) < .15 or donor_values[best] - donor_values[other] < .04:
        return candidates
    if len(candidates) < 2:
        return candidates
    return (candidates[:2] + [outside[best]] + candidates[2:])[:25]


def blind_actions(arm, base, table, sources, weights):
    obs = views_for(arm, table, weights["supported"])
    donors = matched_donors(obs, sources)
    external = {}
    if arm == "r82":
        catalog, blocked = load_catalog()
        external = {q: other_candidates(base[q], obs[q][0], catalog, blocked) for q in donors}
    choices = {q: base[q] + external.get(q, []) for q in donors}
    preds = predict_structures(arm, weights, choices)
    arms = ["genuine", "swapped"] + (["reversed", "expanded", "expanded_swapped", "popularity"] if arm == "r82" else [])
    actions = {}
    for q, original in base.items():
        alt = {a: original for a in arms}
        possible = False
        if q in donors:
            evidence, control = obs[q][1], obs[donors[q]][1]
            head = compared_indices(original, preds, 5)
            possible = len(head) >= 2
            interventions = {"genuine": evidence, "swapped": control}
            if arm == "r82":
                interventions["reversed"] = -evidence
            for label, view in interventions.items():
                if possible:
                    scores = value(arm, preds, [original[i] for i in head], view, weights["mean"])
                    alt[label] = promoted(original, head, scores, MIN_GAIN[arm])
            outside = external.get(q, [])
            if len(outside) >= 2:
                inside = [original[i] for i in compared_indices(original, preds, 25)]
                if inside:
                    for name, view in [("expanded", evidence), ("expanded_swapped", control)]:
                        inner = value(arm, preds, inside, view, weights["mean"])
                        outer = value(arm, preds, outside, view, weights["mean"])
                        alt[name] = proposed(original, outside, outer, inner)
                    if alt["expanded"] != original:
                        alt["popularity"] = (original[:2] + [outside[0]] + original[2:])[:25]
        actions[q] = dict(usable=q in obs, donor=donors.get(q), can_reorder=possible, outside=len(external.get(q, [])),
                          arms={a: listing for a, listing in alt.items() if listing != original})
    return actions, arms


def rank(keys, target):
    return next((i for i, k in enumerate(keys, 1) if k == target), 0)


def ci(diffs, scaffolds):
    _, index = np.unique(scaffolds, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=diffs)
    rng = np.random.default_rng(818204)
    draws = rng.integers(len(counts), size=(2500, len(counts)))
    return np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [.0125, .9875]).tolist()


def reciprocal(ranks):
    r = np.asarray(ranks)
    return np.divide(1., r, out=np.zeros(len(r), float), where=r > 0)


def summarize(frame, arms):
    baseline = reciprocal(frame["baseline"])
    by_arm = {}
    for arm in arms:
        ranks = frame[arm]
        rr = reciprocal(ranks)
        delta = rr - baseline
        by_arm[arm] = dict(mrr25=float(rr.mean()), delta=float(delta.mean()), ci97_5=ci(delta, frame.scaffold),
                           changes=int(frame["changed_" + arm].sum()), rank1=int(ranks.eq(1).sum()),
                           rank1_gained=int((ranks.eq(1) & frame.baseline.ne(1)).sum()),
                           rank1_lost=int((ranks.ne(1) & frame.baseline.eq(1)).sum()),
                           top25_gained=int((ranks.gt(0) & frame.baseline.eq(0)).sum()),
                           top25_lost=int((ranks.eq(0) & frame.baseline.gt(0)).sum()),
                           improved=int((delta > 0).sum()), worse=int((delta < 0).sum()))
    difference = reciprocal(frame.genuine) - reciprocal(frame.swapped)
    return dict(n=len(frame), scaffolds=int(frame.scaffold.nunique()), usable=int(frame.usable.sum()), matched=int(frame.matched.sum()),
                comparable=int(frame.can_reorder.sum()), baseline_mrr25=float(baseline.mean()), baseline_top1=int(frame.baseline.eq(1).sum()),
                control_delta=float(difference.mean()), control_ci97_5=ci(difference, frame.scaffold), **by_arm)


def evaluate_arm(arm, base_path, model_folder):
    from rdkit import rdBase
    assert rdBase.rdkitVersion == "2026.03.3"
    builds = json.loads((HERE / "build.json").read_bytes())
    assert sha(HERE / "features.py") == builds[arm]["features"] and sha(HERE / "PROTOCOL.txt") == builds[arm]["protocol"]
    freeze = json.loads((HERE / "comparison_freeze.json").read_bytes())
    assert sha(HERE / "compare.py") == freeze["comparator"]
    panel = json.loads((R80 / "panel.json").read_bytes())
    lock = json.loads((base_path.parent / "r80_lock.json").read_bytes())
    r80_build = json.loads((R80 / "build.json").read_bytes())
    assert lock["status"] == "BASELINE_LOCKED" and lock["prediction_sha"] == sha(base_path)
    assert all(lock[k] == r80_build[k] for k in ("protocol", "observed", "mask_sha")) and lock["source"] == r80_build["source_sha"]
    assert sha(R80_CACHE / "queries.parquet") == panel["queries"] and sha(R80_CACHE / "mask.json") == panel["mask"]
    model_path = model_folder / (arm + "_model.npz")
    receipt = json.loads((model_folder / (arm + "_receipt.json")).read_bytes())
    assert receipt["model_sha"] == sha(model_path) and receipt["roster"] == builds[arm]["plan"]
    spectra = pq.read_table(R80_CACHE / "queries.parquet")
    base_rows = pd.read_csv(base_path, dtype=str, keep_default_na=False).set_index("molecule_id")
    base = {q: [s.strip() for s in seq.split(";") if s.strip()] for q, seq in base_rows.smiles.items()}
    assert sha(R80_CACHE / "evaluation_only.csv") == panel["truth"]
    sources = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["source", "query"]).set_index("query").source.to_dict()
    assert len(base) == len(base_rows) == 500 and set(base) == set(sources) == set(spectra.column("molecule_id").to_pylist())
    assert all(1 <= len(x) <= 25 for x in base.values())
    with np.load(model_path, allow_pickle=False) as weights, threadpool_limits(limits=2):
        actions, arms = blind_actions(arm, base, spectra, sources, dict(weights))
    seal = CACHE / (arm + "_blind_actions.json")
    save_json(seal, dict(arm=arm, baseline=sha(base_path), model=receipt["model_sha"], comparator=freeze["comparator"], actions=actions))
    truth = pd.read_csv(R80_CACHE / "evaluation_only.csv")
    rows = []
    for member in truth.itertuples(index=False):
        q = member.query
        a = actions[q]
        original = list(map(identity, base[q]))
        reserve = (not member.known_prior_scaffold and
                   hashlib.sha256(f"R80|reserve|{member.scaffold}".encode()).digest()[0] < 128)
        record = dict(query=q, source=member.source, scaffold=member.scaffold, reserve=reserve, usable=a["usable"],
                      matched=a["donor"] is not None, can_reorder=a["can_reorder"], outside=a["outside"], baseline=rank(original, member.key))
        for label in arms:
            listing = a["arms"].get(label)
            record[label] = rank(list(map(identity, listing)), member.key) if listing is not None else record["baseline"]
            record["changed_" + label] = listing is not None
        rows.append(record)
    frame = pd.DataFrame(rows)
    assert len(frame) == 500 and int(frame.reserve.sum()) == 199
    subsets = dict(all=summarize(frame, arms), reserve=summarize(frame[frame.reserve], arms), development=summarize(frame[~frame.reserve], arms),
                   by_source={s: summarize(v, arms) for s, v in frame.groupby("source")},
                   reserve_by_source={s: summarize(v, arms) for s, v in frame[frame.reserve].groupby("source")})
    hold = subsets["reserve"]
    natural = subsets["reserve_by_source"]["enveda-np-examples"]["genuine"]["delta"]
    passed = hold["genuine"]["delta"] >= .013 and hold["genuine"]["ci97_5"][0] > 0 and hold["control_ci97_5"][0] > 0 and natural >= 0
    report = dict(arm=arm, adopt=bool(passed), public_leaderboard_measured=False, actions_sha=sha(seal),
                  protocol=builds[arm]["protocol"], internal=receipt["internal_isomers"], **subsets)
    frame.to_csv(HERE / (arm + "_by_query.csv"), index=False)
    save_json(HERE / (arm + "_results.json"), report)
    return report

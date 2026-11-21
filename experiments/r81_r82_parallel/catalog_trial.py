"""Development-only retrieval from measured precursor mass and a structurally supported catalogue."""
import hashlib
import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from compare import ADDUCT_MASS, ci, load_catalog, matched_donors, predict_structures, promoted, rank, reciprocal
from controls_compare import endpoints
from curate import CACHE, HERE, R80, R80_CACHE, save_json, sha
from features import center_angular_score, condition_pair, fingerprint

ARMS = ("delta", "two_energies", "swapped")


def roster_and_views():
    panel = json.loads((R80 / "panel.json").read_bytes())
    assert sha(R80_CACHE / "queries.parquet") == panel["queries"] and sha(R80_CACHE / "evaluation_only.csv") == panel["truth"]
    table = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["query", "scaffold", "known_prior_scaffold", "source"])
    reserve = [not r.known_prior_scaffold and hashlib.sha256(f"R80|reserve|{r.scaffold}".encode()).digest()[0] < 128
               for r in table.itertuples(index=False)]
    cohort = table[~np.asarray(reserve)].set_index("query")
    assert len(cohort) == 301
    rows = defaultdict(list)
    for o in pq.read_table(R80_CACHE / "queries.parquet").to_pylist():
        if o["molecule_id"] in cohort.index:
            rows[o["molecule_id"]].append(o)
    obs, ends, masses = {}, {}, {}
    for q, scans in rows.items():
        pair = condition_pair(scans)
        if pair is None:
            masses[q] = float(np.median([r["precursor_mz"] - ADDUCT_MASS[r["adduct"]] for r in scans]))
        else:
            obs[q] = pair
            ends[q] = endpoints(scans)
            masses[q] = pair[0] - ADDUCT_MASS["[M+H]+"]
    return cohort, obs, ends, masses


def candidate_sets(masses):
    catalogue, blocked = load_catalog()
    # These are precomputed SMILES-to-metric identities, with on-demand RDKit fallback.
    from audit import identities
    _, key = identities()
    choices = {}
    for q, mass in masses.items():
        lo = catalogue.mass.searchsorted(mass * (1 - 1.e-5))
        hi = catalogue.mass.searchsorted(mass * (1 + 1.e-5), side="right")
        window = catalogue.iloc[lo:hi].sort_values(["pop", "pid"], ascending=[False, True])
        kept, seen = [], set(blocked)
        for smiles in window.smiles:
            k = key(smiles)
            if k and k not in seen and fingerprint(smiles) is not None:
                kept.append(smiles)
                seen.add(k)
            if len(kept) == 256:
                break
        choices[q] = kept
    return choices, key


def seals():
    cohort, obs, ends, masses = roster_and_views()
    candidates, key = candidate_sets(masses)
    donors = matched_donors(obs, cohort.source.to_dict())
    eligible = {q: candidates[q] for q in donors if len(candidates[q]) >= 2}
    predictors, means, pins = {}, {}, {}
    for arm in ("r82", "r83"):
        receipt = json.loads((HERE / (arm + "_receipt.json")).read_bytes())
        path = CACHE / (arm + "_v1") / (arm + "_model.npz")
        assert sha(path) == receipt["model_sha"]
        pins[arm] = receipt["model_sha"]
        with np.load(path, allow_pickle=False) as local:
            for name in (["delta"] if arm == "r82" else ["low", "high"]):
                weights = dict(local) if arm == "r82" else {k[len(name) + 1:]: local[k] for k in local.files if k.startswith(name + "_")}
                predictors[name] = predict_structures("r82", weights, eligible)
                means[name] = weights["mean"]
    result = {}
    for q, c in candidates.items():
        keys = [key(s) for s in c]
        lists = {name: keys[:25] for name in ARMS}
        if q in eligible:
            diff = np.stack([predictors["delta"][s] for s in c])
            fixed = [np.stack([predictors[name][s] for s in c]) for name in ("low", "high")]
            score = dict(delta=center_angular_score(diff, obs[q][1], means["delta"]))
            for name, query in [("two_energies", q), ("swapped", donors[q])]:
                parts = [center_angular_score(p, e, means[n]) for p, e, n in zip(fixed, ends[query], ["low", "high"])]
                score[name] = np.mean(parts, axis=0)
            for name in ARMS:
                lists[name] = promoted(keys, list(range(len(c))), score[name], .12)[:25]
        result[q] = dict(catalogue=keys, predictions=lists, paired=q in obs, matched=q in donors, donor=donors.get(q))
    file = CACHE / "catalog_blind.json"
    save_json(file, dict(protocol=sha(HERE / "CATALOGO.txt"), source=sha(HERE / "catalog_trial.py"), models=pins, by_query=result))
    return file, cohort


def report(file, cohort):
    packet = json.loads(file.read_bytes())
    keys = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["query", "key"]).set_index("query").key.loc[cohort.index]
    output = []
    for q, x in packet["by_query"].items():
        truth = keys[q]
        catalog = x["catalogue"]
        base = catalog[:25]
        r = dict(query=q, source=cohort.loc[q, "source"], scaffold=cohort.loc[q, "scaffold"], paired=x["paired"], matched=x["matched"],
                 size=len(catalog), in_catalogue=truth in catalog, baseline=rank(base, truth))
        for name in ARMS:
            listing = x["predictions"][name]
            r[name], r["changed_" + name] = rank(listing, truth), listing != base
        output.append(r)
    df = pd.DataFrame(output)
    assert len(df) == 301 and df["query"].is_unique
    def summary(f):
        base = reciprocal(f.baseline)
        answer = dict(n=len(f), paired=int(f.paired.sum()), matched=int(f.matched.sum()), catalog_contains_target=int(f.in_catalogue.sum()),
                      baseline_mrr25=float(base.mean()), baseline_rank1=int((base == 1).sum()), baseline_top25=int((base > 0).sum()))
        for arm in ARMS:
            r = reciprocal(f[arm])
            d = r - base
            answer[arm] = dict(mrr25=float(r.mean()), delta=float(d.mean()), ci97_5=ci(d, f.scaffold), changes=int(f["changed_" + arm].sum()),
                               first_gained=int(((r == 1) & (base != 1)).sum()), first_lost=int(((r != 1) & (base == 1)).sum()),
                               entered25=int(((r > 0) & (base == 0)).sum()), dropped25=int(((r == 0) & (base > 0)).sum()))
        return answer
    results = dict(all=summary(df), by_source={s: summary(g) for s, g in df.groupby("source")}, predictions_sha=sha(file),
                   reference="popularity_within_measured_mass_window", on_V589=False, on_leaderboard=False)
    save_json(HERE / "catalog_results.json", results)
    df.to_csv(HERE / "catalog_by_query.csv", index=False)
    print(json.dumps(results["all"]), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        file, cohort = seals()
        report(file, cohort)

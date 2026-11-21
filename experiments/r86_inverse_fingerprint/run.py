"""Freeze both policies on calibration; score the held-out scaffolds only after sealing predictions."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from shared import CACHE85, EXP, R85, RESULTS, WORK, read, save, sha
from compare import rank, reciprocal

THRESHOLDS = ("all", -2., -1., 0., .5, 1., 2., "off")


def admitted(proposal, threshold):
    if threshold == "off" or proposal is None or not proposal["supported"]:
        return None
    if threshold != "all" and proposal["confidence"] < threshold:
        return None
    return [proposal["slot"], proposal["new"]]


def materialize(row, action):
    base = row["base"].copy()
    if action is None:
        return base
    slot, index = action
    assert 10 <= slot < len(base) <= 25 and base[slot] < 25 <= index < len(row["keys"])
    assert index not in base and len(set(base)) == len(base)
    base[slot] = index
    return base


def target_index(row, key):
    try:
        return row["keys"].index(key)
    except ValueError:
        return -1


def calibrate(cases, truths, arm):
    assert set(cases) == set(truths.index)
    targets = {q:target_index(row, truths[q]) for q,row in cases.items()}
    base = np.array([rank(row["base"], targets[q]) for q,row in cases.items()])
    grid = []
    for th in THRESHOLDS:
        actions = {q:admitted(row[arm], th) for q,row in cases.items()}
        ranks = np.array([rank(materialize(row, actions[q]), targets[q]) for q,row in cases.items()])
        grid.append(dict(threshold=th, changes=sum(a is not None for a in actions.values()),
                         rescued=int(((base == 0) & (ranks > 0)).sum()), expelled=int(((base > 0) & (ranks == 0)).sum()),
                         delta_mrr=float((reciprocal(ranks)-reciprocal(base)).mean())))
    eligible = [z for z in grid if z["expelled"] == 0]
    winner = max(eligible, key=lambda x:(x["rescued"], x["delta_mrr"], -x["changes"]))
    return dict(chosen=winner, grid=grid)


def freeze_decisions(fresh, config):
    actions = {}
    for q,row in fresh.items():
        a = admitted(row["inverse"], config["inverse"]["chosen"]["threshold"])
        control = admitted(row["two"], config["two"]["chosen"]["threshold"])
        swapped = [a[0], row["swap"]["new"]] if a is not None and row["swap"] is not None else None
        acts = dict(r86=a, two=control, swapped=swapped)
        for action in acts.values():
            materialize(row, action)
        actions[q] = acts
    path = WORK/"fresh_actions.json"
    save(path, actions)
    result = dict(actions=sha(path), calibration=sha(RESULTS/"calibration.json"), evidence=sha(RESULTS/"evidence_lock.json"),
                  protocol=sha(EXP/"PROTOCOL.txt"), scorer=sha(EXP/"run.py"), code=sha(EXP/"shared.py"), n=len(actions))
    save(RESULTS/"decisions_lock.json", result)
    return actions


def paired_ci(values, scaffolds):
    _, indices = np.unique(scaffolds, return_inverse=True)
    count = np.bincount(indices)
    sums = np.bincount(indices, weights=np.asarray(values))
    rng = np.random.default_rng(86015)
    estimates = []
    for _ in range(20):
        pick = rng.integers(0, len(count), size=(250, len(count)))
        estimates.extend(sums[pick].sum(axis=1)/count[pick].sum(axis=1))
    return np.quantile(estimates, [.025,.975]).tolist()


def outcomes(rows):
    base = rows.r85.to_numpy()
    result = dict(n=len(rows), scaffolds=rows.scaffold.nunique(), in_pool=int(rows.in_pool.sum()),
                  usable_inverse=int(rows.conditions.gt(0).sum()), paired=int(rows.paired.sum()),
                  r85_top25=int((base > 0).sum()), r85_mrr=float(reciprocal(base).mean()),
                  popularity_top25=int(rows.original.gt(0).sum()), popularity_mrr=float(reciprocal(rows.original).mean()))
    for name in ("r86", "two", "swapped"):
        r = rows[name].to_numpy()
        ch = rows["changed_"+name].to_numpy()
        d = reciprocal(r)-reciprocal(base)
        risk = int(((base > 0)&ch).sum())
        expulsions = int(((base > 0)&(r == 0)).sum())
        result[name] = dict(changes=int(ch.sum()), rescued=int(((base == 0)&(r > 0)).sum()), expelled=expulsions,
            retained_demoted=int(((r > base)&(base > 0)).sum()), lost_leaders=int(((base == 1)&(r != 1)).sum()),
            at_risk=risk, upper95_eviction=float(beta.ppf(.95, expulsions+1, risk-expulsions)) if risk>expulsions else (1. if risk else None),
            top25=int((r > 0).sum()), mrr=float(reciprocal(r).mean()), delta_mrr=float(d.mean()), ci95=paired_ci(d, rows.scaffold))
        assert result[name]["retained_demoted"] == result[name]["lost_leaders"] == 0
    for other in ("two", "swapped"):
        r = rows.r86.to_numpy()
        s = rows[other].to_numpy()
        wins, losses = int(((r > 0)&(s == 0)).sum()), int(((s > 0)&(r == 0)).sum())
        diff = reciprocal(r)-reciprocal(s)
        result["versus_"+other] = dict(only_r86_top25=wins, only_control_top25=losses, both_new=int(((base == 0)&(r > 0)&(s > 0)).sum()),
            delta_mrr=float(diff.mean()), ci95=paired_ci(diff, rows.scaffold),
            p_paired_top25=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.)
    return result


def evaluate():
    lock = read(RESULTS/"evidence_lock.json")
    assert all(sha(WORK/(s+"_evidence.json")) == lock[s] for s in ("cal","fresh"))
    assert lock["generator"] == sha(EXP/"evidence.py") and lock["protocol"] == sha(EXP/"PROTOCOL.txt")
    assert lock["training"] == sha(WORK/"fingerprint.pt") and lock["baseline"] == sha(R85/"model_lock.json")
    ref = read(R85/"references.json")
    assert sha(CACHE85/"reference_truth.csv") == ref["reference_truth"]
    truth = pd.read_csv(CACHE85/"reference_truth.csv")
    cal = truth.loc[truth.split.eq("cal")].set_index("query").key
    cases = read(WORK/"cal_evidence.json")
    config = {arm:calibrate(cases, cal, arm) for arm in ("inverse", "two")}
    save(RESULTS/"calibration.json", config)
    fresh = read(WORK/"fresh_evidence.json")
    actions = freeze_decisions(fresh, config)
    # Fresh labels are first loaded by the evaluator after the complete decision file is sealed.
    panel = read(RESULTS/"panel.json")
    assert sha(WORK/"fresh_truth.csv") == panel["truth"] and sha(WORK/"fresh_actions.json") == read(RESULTS/"decisions_lock.json")["actions"]
    labels = pd.read_csv(WORK/"fresh_truth.csv")
    assert labels.scaffold.is_unique and set(labels["query"]) == set(fresh)
    assert set(labels.scaffold).isdisjoint(truth.scaffold) and set(labels.key).isdisjoint(truth.key)
    verdicts = []
    for r in labels.itertuples(index=False):
        row, acts = fresh[r.query], actions[r.query]
        ix = target_index(row, r.key)
        base = row["base"]
        original = min(25,len(row["keys"]))
        out = dict(query=r.query, scaffold=int(r.scaffold), source=r.source, key=r.key, in_pool=ix >= 0,
                   conditions=row["conditions"], paired=row["paired"], original=rank(range(original), ix), r85=rank(base, ix))
        for arm, a in acts.items():
            changed = materialize(row, a)
            out[arm] = rank(changed, ix)
            out["changed_"+arm] = a is not None
            out["added_"+arm] = row["keys"][a[1]] if a is not None else ""
            out["removed_"+arm] = row["keys"][base[a[0]]] if a is not None else ""
            out["slot_"+arm] = a[0]+1 if a is not None else 0
        verdicts.append(out)
    frame = pd.DataFrame(verdicts)
    target = RESULTS/"por_molecula.csv"
    frame.to_csv(target, index=False, lineterminator="\n")
    all_results = outcomes(frame)
    primary = all_results["r86"]
    passed = primary["rescued"] >= 3 and primary["expelled"] == 0 and primary["retained_demoted"] == 0 and primary["ci95"][0] > 0
    metrics = dict(all=all_results, by_source={s:outcomes(f) for s,f in frame.groupby("source")},
                   panel_sources=panel["by_source"], reaches_confirmation_gate=bool(passed),
                   exceeds_two_energy_control=bool(all_results["versus_two"]["ci95"][0] > 0),
                   lock=sha(RESULTS/"decisions_lock.json"), per_query=sha(target), official_v589=False)
    save(RESULTS/"metrics.json", metrics)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json", metrics)
    print("Resultados", all_results, flush=True)


if __name__ == "__main__":
    evaluate()

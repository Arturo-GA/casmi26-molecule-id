"""Prepare the R80 spectral evidence, then score the frozen, real V589/R85 lists as soon as available."""
import argparse
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from shared import CACHE85, EXP, R85, RESULTS, WORK, read, save, sha
from common import OLD_CACHE, PREV, R80, R80_CACHE, bucket
from compare import ADDUCT_MASS, identity, rank, reciprocal
from catalog_trial import candidate_sets
from controls_compare import endpoints
from evidence import inverse_vectors, normalized_readouts, projected, queries
from features import condition_pair, fingerprint
from policy import apply_action
from protected import model
from run import paired_ci

BASE_PATH = R80_CACHE/"remote_v1/r80_blind_rankings.csv"
BANK = WORK/"r80_spectral_bank.json"
LOCK = RESULTS/"confirmation_lock.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def views(scans):
    pairs = {q:p for q,r in scans.items() if (p:=condition_pair(r)) is not None}
    masses = {q:(pairs[q][0]-ADDUCT_MASS["[M+H]+"] if q in pairs else
                 float(np.median([r["precursor_mz"]-ADDUCT_MASS[r["adduct"]] for r in rows]))) for q, rows in scans.items()}
    return {q:endpoints(scans[q]) for q in pairs}, masses


def raw_scores(scans, groups, energies):
    structures = sorted({s for v in groups.values() for s in v if s and fingerprint(s) is not None})
    index = {s:i for i,s in enumerate(structures)}
    factors, query, _ = inverse_vectors(scans, structures)
    anchors, _ = model()
    forward = normalized_readouts(structures, anchors)
    output = {}
    for q,items in groups.items():
        ids = [index[s] for s in items if s in index]
        valid = [s for s in items if s in index]
        if not valid:
            output[q] = {}
            continue
        inv = (factors[ids] @ query[q]).cpu().tolist() if q in query else [None]*len(valid)
        old = projected(forward, ids, anchors, energies[q]).mean(1).tolist() if q in energies else [None]*len(valid)
        output[q] = {s:[p,o] for s,p,o in zip(valid,inv,old)}
    return output


def transfer_inputs():
    checks = read(RESULTS/"verification.json")
    assert checks["report"] == sha(RESULTS/"metrics.json") and read(RESULTS/"metrics.json")["reaches_confirmation_gate"]
    panel = read(R80/"panel.json")
    assert panel["queries"] == sha(R80_CACHE/"queries.parquet")
    return dict(protocol=sha(EXP/"CONFIRMACION.txt"), program=sha(EXP/"confirmation.py"), training=sha(WORK/"fingerprint.pt"),
                calibration=sha(RESULTS/"calibration.json"), evidence=sha(EXP/"evidence.py"), classifier=sha(R85/"model_lock.json"),
                earlier=checks["report"], spectra=panel["queries"], mask=panel["mask"])


def prepare():
    pins = transfer_inputs()
    scans = queries(R80_CACHE/"queries.parquet")
    energies, masses = views(scans)
    groups, identify = candidate_sets(masses)
    scores = raw_scores(scans, groups, energies)
    entries = {q:dict(pool=[[s, identify(s), scores[q][s]] for s in v]) for q,v in groups.items()}
    save(BANK, entries)
    save(LOCK, dict(pins=pins, bank=sha(BANK), queries=len(groups), paired=len(energies), prepared=utc(),
                    device=torch.cuda.get_device_name(), candidates=sum(map(len,groups.values()))))
    print("Evidencia de R80 fijada", len(groups), torch.cuda.get_device_name(), flush=True)


def scale(pool, values):
    matrix = np.asarray(pool, dtype=float)
    return (np.asarray(values, dtype=float)-matrix.mean()) / max(float(matrix.std()), 1.e-7)


def arm_scores(pool, candidates, arm):
    if not pool or not candidates:
        return None
    p = np.asarray(pool, dtype=float)
    v = np.asarray(candidates, dtype=float)
    if arm == "two":
        return scale(p[:,1], v[:,1]) if np.isfinite(v[:,1]).all() and np.isfinite(p[:,1]).all() else None
    if not np.isfinite(v[:,0]).all() or not np.isfinite(p[:,0]).all():
        return None
    inv = scale(p[:,0], v[:,0])
    if np.isfinite(v[:,1]).all() and np.isfinite(p[:,1]).all():
        return .65*inv + .35*scale(p[:,1], v[:,1])
    return inv


def transfer_action(current, original, outside, scores, threshold):
    """Scores contain all incumbents in order, followed by eligible outsiders in catalogue order."""
    if scores is None or not outside or not current or threshold == "off":
        return None
    n = len(current)
    inside = scores[:n]
    extras = scores[n:]
    i = int(np.argmax(extras))
    second = float(max(np.delete(extras, i))) if len(extras)>1 else -np.inf
    best = float(extras[i])
    confidence = best-max(max(inside), second)
    if best-second <= 1.e-7 or (threshold != "all" and confidence < threshold):
        return None
    if n < 25:
        slot = n
        weakest = min(inside)
    else:
        slots = [j for j in range(10,n) if current[j] in original and
                 (current[j] in current[:j] or current[j] not in current[j+1:])]
        if not slots:
            return None
        slot = min(slots, key=lambda j:(inside[j], -j))
        weakest = inside[slot]
    return [slot, outside[i]] if best-weakest >= .3 else None


def replace(keys, action):
    result = list(keys)
    if action is not None:
        slot, key = action
        assert key and key not in result
        if slot == len(result):
            assert len(result)<25
            result.append(key)
        else:
            assert 10<=slot<len(result)<=25
            result[slot] = key
    return result


def load_rankings():
    src = read(BASE_PATH.parent/"r80_lock.json")
    build = read(R80/"build.json")
    assert src["status"] == "BASELINE_LOCKED" and src["prediction_sha"] == sha(BASE_PATH)
    assert all(src[k] == build[k] for k in ("protocol","observed","mask_sha")) and src["source"] == build["source_sha"]
    table = pd.read_csv(BASE_PATH, dtype=str, keep_default_na=False).set_index("molecule_id")
    assert table.index.is_unique and len(table) == 500
    v589 = {q:[s.strip() for s in seq.split(";") if s.strip()] for q,seq in table.smiles.items()}
    nominations = read(OLD_CACHE/"r84_actions.json")
    assert nominations["base"] == sha(BASE_PATH) and nominations["sources"] == read(PREV/"r84_freeze.json")["sources"]
    accepted = read(CACHE85/"v589_actions.json")
    assert accepted["model_lock"] == sha(R85/"model_lock.json") and set(accepted["by_query"]) == set(v589)
    r85 = {}
    for q, old in v589.items():
        a = accepted["by_query"][q].get("full")
        new = nominations["actions"].get(q, {}).get("genuine")
        r85[q] = apply_action(old, new, a)
    return v589, r85


def confirm():
    freeze = read(LOCK)
    assert freeze["pins"] == transfer_inputs() and sha(BANK) == freeze["bank"]
    bank = read(BANK)
    base, current = load_rankings()
    assert set(base) == set(bank)
    scans = queries(R80_CACHE/"queries.parquet")
    energies, _ = views(scans)
    known = {q:{s:raw for s,k,raw in e["pool"]} for q,e in bank.items()}
    missing = {q:[s for s in seq if s not in known[q]] for q,seq in current.items()}
    extras = raw_scores(scans, missing, energies)
    cfg = read(RESULTS/"calibration.json")
    decisions = {}
    for q, smiles in current.items():
        pool = bank[q]["pool"]
        base_keys = list(map(identity, base[q]))
        current_keys = list(map(identity, smiles))
        forbidden = set(base_keys+current_keys)
        outsiders = [(k,raw) for _,k,raw in pool[25:] if k not in forbidden]
        record = dict(v589=base_keys, r85=current_keys, r86=None, two=None)
        options = {**known[q], **extras[q]}
        if all(current_keys) and all(s in options for s in smiles) and outsiders:
            raw = [options[s] for s in smiles] + [raw for k,raw in outsiders]
            keys = [k for k,raw in outsiders]
            for output, arm in (("r86","inverse"), ("two","two")):
                values = arm_scores([v for s,k,v in pool], raw, arm)
                a = transfer_action(current_keys, set(base_keys), keys, values, cfg[arm]["chosen"]["threshold"])
                if a is not None:
                    assert a[1] not in forbidden
                replace(current_keys, a)
                record[output] = a
        decisions[q] = record
    path = WORK/"v589_confirmed_actions.json"
    save(path, decisions)
    save(RESULTS/"v589_actions_lock.json", dict(actions=sha(path), base=sha(BASE_PATH), r85=sha(CACHE85/"v589_actions.json"),
         params=sha(LOCK), utc=utc()))
    # Load reserve membership and answers only after sealing both experimental arms.
    panel = read(R80/"panel.json")
    assert sha(R80_CACHE/"evaluation_only.csv") == panel["truth"]
    labels = pd.read_csv(R80_CACHE/"evaluation_only.csv")
    records = []
    for r in labels.itertuples(index=False):
        info = decisions[r.query]
        before = info["r85"]
        row = dict(query=r.query, key=r.key, scaffold=r.scaffold, source=r.source,
                   reserve=not r.known_prior_scaffold and bucket("R80|reserve",int(r.scaffold))<128,
                   v589=rank(info["v589"],r.key), r85=rank(before,r.key))
        for arm in ("r86","two"):
            a = info[arm]
            row[arm] = rank(replace(before, a), r.key)
            row["changed_"+arm] = a is not None
            row["vacancy_"+arm] = a is not None and a[0] == len(before)
        records.append(row)
    frame = pd.DataFrame(records)
    assert len(frame)==500 and frame.reserve.sum()==199
    previous = pd.read_csv(R85/"v589_by_query.csv").set_index("query")
    ordered = frame.set_index("query").loc[previous.index]
    assert np.array_equal(ordered.r85, previous.full) and np.array_equal(ordered.v589, previous.baseline)
    def result(g):
        out = dict(n=len(g), scaffolds=g.scaffold.nunique(), changes=int(g.changed_r86.sum()), appended=int(g.vacancy_r86.sum()))
        for ref in ("v589", "r85","two"):
            a, b = g[ref].to_numpy(), g.r86.to_numpy()
            delta = reciprocal(b)-reciprocal(a)
            out[ref] = dict(previous_mrr=float(reciprocal(a).mean()), final_mrr=float(reciprocal(b).mean()), delta=float(delta.mean()),
                            ci95=paired_ci(delta,g.scaffold), rescued=int(((a==0)&(b>0)).sum()), expelled=int(((a>0)&(b==0)).sum()),
                            demoted_inside=int(((a>0)&(b>a)).sum()))
        return out
    hold = frame.loc[frame.reserve]
    primary = result(hold)
    groups = {s:result(g) for s,g in hold.groupby("source")}
    a = primary["r85"]
    meets = (a["rescued"]>=3 and a["expelled"]==a["demoted_inside"]==0 and a["ci95"][0]>0 and
             all(g["v589"]["expelled"]==0 and g["v589"]["delta"]>=0 for g in groups.values()))
    frame.to_csv(RESULTS/"v589_por_molecula.csv",index=False,lineterminator="\n")
    save(RESULTS/"v589_results.json", dict(reserve=primary, by_source=groups, all=result(frame),
         passes=bool(meets), actions=sha(path), official_leaderboard=False))
    print("Comparación V589 completada", primary, flush=True)


def follow():
    path = RESULTS/"confirmation_state.json"
    save(path, dict(phase="ESPERANDO_LISTAS_V589", pid=os.getpid(), lock=sha(LOCK), utc=utc()))
    required = (BASE_PATH, BASE_PATH.parent/"r80_lock.json", OLD_CACHE/"r84_actions.json",
                CACHE85/"v589_actions.json", R85/"v589_by_query.csv", R85/"v589_results.json")
    while not all(p.exists() for p in required):
        stages = {read(R80/"state.json")["phase"], read(R85/"follow.json")["phase"]}
        failed = stages.intersection({"ERROR","CANCELLED","CANCELED","FOLLOWUP_ERROR","ERROR_LOCAL","V589_REQUIERE_RECUPERACION"})
        if failed and not all(p.exists() for p in required):
            raise RuntimeError("El productor de las listas requiere revisión: "+str(sorted(failed)))
        time.sleep(50)
    confirm()
    save(path,dict(phase="EVALUADO", pid=os.getpid(), results=sha(RESULTS/"v589_results.json"), utc=utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare","follow"])
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.stage == "prepare":
        prepare()
    else:
        try:
            follow()
        except Exception as exc:
            save(RESULTS/"confirmation_state.json",dict(phase="REQUIERE_REVISION", error=repr(exc), utc=utc()))
            raise

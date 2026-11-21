"""Evaluate frozen R89 on the genuine V589-to-R86 rankings when R80 makes them available."""
import argparse
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from config import EXP, PREV_RESULTS, PREV_WORK, R86, RESULTS, WORK, WORK86, read, save, sha
from bank import observed_features
from catalog_trial import candidate_sets
from common import R80, R80_CACHE, bucket
from compare import identity, rank, reciprocal
from confirmation import load_rankings, raw_scores, replace, scale, transfer_action, views
from experiments.r86_inverse_fingerprint.run import paired_ci
from features import fingerprint
from guard import protected_action
from score_model import load_model, molecular_vectors, spectral_vectors
from shortlists import queries


def now():
    return datetime.now(timezone.utc).isoformat()


def pins():
    m = read(RESULTS/"metrics.json")
    assert m["passes"] and m["actions"]==sha(WORK/"blind.json")
    sources = {}
    for arm in ("contrast","peaks"):
        rec = read(PREV_RESULTS/(arm+"_scores.json"))
        assert rec["reserved"]==sha(PREV_WORK/(arm+"_reserve.json")) and rec["model"]==sha(PREV_WORK/(arm+".pt"))
        sources[arm] = rec["reserved"]
    old = read(R86/"results/confirmation_lock.json")
    assert old["bank"]==sha(WORK86/"r80_spectral_bank.json")
    return dict(guard=sha(EXP/"guard.py"),implementation=sha(EXP/"transfer.py"),protocol=sha(EXP/"PROTOCOL.txt"),
                validation=sha(RESULTS/"metrics.json"),r86_bank=old["bank"],reserved_scores=sources,
                calibration=sha(PREV_RESULTS/"calibration.json"),r86_weights=sha(WORK86/"fingerprint.pt"))


@torch.inference_mode()
def extra_readouts(scans, groups):
    if not any(groups.values()):
        return {q:{} for q in groups}
    energies,_ = views(scans)
    out = raw_scores(scans,groups,energies)
    valid = sorted({s for entry in out.values() for s in entry})
    lookup = {s:i for i,s in enumerate(valid)}
    obs = None
    for arm in ("contrast","peaks"):
        net,w = load_model(arm)
        if obs is None:
            obs = observed_features(scans,w["names"])
        vec = spectral_vectors(arm,net,w["prior"],obs)
        encoded = torch.empty((len(valid),160 if arm=="contrast" else 2048),device="cuda")
        for a in range(0,len(valid),512):
            bits = torch.as_tensor(np.stack([fingerprint(s) for s in valid[a:a+512]]),device="cuda",dtype=torch.float32)
            encoded[a:a+len(bits)] = molecular_vectors(arm,net,bits,w["prior"])
        for q,entry in out.items():
            if entry and q in vec:
                z = (encoded[[lookup[s] for s in entry]]@vec[q]).cpu().tolist()
            else:
                z = [None]*len(entry)
            for s,val in zip(entry,z):
                entry[s].append(val)
    return out


def assignment(pool, old_smiles, current, keys, excluded, extra, thresholds):
    actions = dict(contrast=None,two_next=None,guard=None)
    valid = {s:raw for s,k,raw in pool}
    valid.update(extra)
    if not all(keys) or any(s not in valid for s in current):
        return actions
    outsiders = [(k,raw) for s,k,raw in pool[25:] if k not in excluded]
    if not outsiders:
        return actions
    matrix = np.asarray([r for s,k,r in pool],dtype=float)
    values = np.asarray([valid[s] for s in current]+[r for k,r in outsiders],dtype=float)
    z = [scale(matrix[:,i],values[:,i]) if np.isfinite(matrix[:,i]).all() and np.isfinite(values[:,i]).all() else None
         for i in range(4)]
    inv,two,contrast,peaks = z
    combined = contrast if (two is None or contrast is None) else .75*contrast+.25*two
    targets = [k for k,r in outsiders]
    original = set(map(identity,old_smiles))
    for arm,signal in (("two_next",two),("contrast",combined)):
        actions[arm] = transfer_action(keys,original,targets,signal,thresholds[arm])
    a = actions["contrast"]
    if a is not None:
        n = len(keys)
        candidate = a[1]
        supports = [v[:n] for v in (combined,inv,peaks,two) if v is not None]
        actions["guard"] = protected_action(keys,original,candidate,combined[n+targets.index(candidate)],
                                             combined[:n],supports)
    return actions


def thresholds():
    params = read(PREV_RESULTS/"calibration.json")["policies"]
    return {a:v["chosen"]["threshold"] for a,v in params.items()}


def check_and_lock():
    manifest = pins()
    older = queries(PREV_WORK/"hold_queries.parquet")
    fresh = queries(WORK/"queries.parquet")
    fixed = {q:fresh[q] for q in sorted(fresh)[:24]}
    fixed["X87_0864"] = older["X87_0864"]
    _,masses = views(fixed)
    groups,lookup = candidate_sets(masses)
    raw = extra_readouts(fixed,groups)
    prior = read(WORK/"blind.json")
    th = thresholds()
    checked = 0
    for q,smiles in groups.items():
        row = prior[q]
        k = [lookup(s) for s in smiles]
        assert k==row["keys"]
        b = row["base"]
        cur = [smiles[i] for i in b]
        keys = [k[i] for i in b]
        pool = [(s,key,raw[q][s]) for s,key in zip(smiles,k)]
        actual = assignment(pool,smiles[:25],cur,keys,set(k[:25]+keys),{},th)
        for arm,a in actual.items():
            expected = row[arm]
            assert a==([expected[0],k[expected[1]]] if expected is not None else None),(q,arm,a,expected)
            checked += 1
    save(RESULTS/"transfer_lock.json",dict(pins=manifest,utc=now(),adapter_decisions_checked=checked,real_spectra_queries=len(fixed)))
    print("Adaptador verificado",checked,"decisiones",flush=True)


def confirm():
    assert read(RESULTS/"transfer_lock.json")["pins"]==pins()
    v589,r85 = load_rankings()
    lower = read(WORK86/"v589_confirmed_actions.json")
    assert sha(WORK86/"v589_confirmed_actions.json")==read(R86/"results/v589_actions_lock.json")["actions"]
    existing = read(WORK86/"r80_spectral_bank.json")
    neural = {arm:read(PREV_WORK/(arm+"_reserve.json")) for arm in ("contrast","peaks")}
    assert set(v589)==set(r85)==set(lower)==set(existing)==set(neural["contrast"])==set(neural["peaks"])
    current, pools,missing = {},{},{}
    for q,r in existing.items():
        p = r["pool"]
        for a in neural:
            assert neural[a][q] is None or len(neural[a][q])==len(p)
        pool = [(s,k,vals+[neural[a][q][i] if neural[a][q] is not None else None for a in ("contrast","peaks")])
                for i,(s,k,vals) in enumerate(p)]
        pools[q] = pool
        by_key = {k:s for s,k,raw in pool}
        a = lower[q]["r86"]
        current[q] = replace(r85[q],[a[0],by_key[a[1]]] if a else None)
        assert list(map(identity,r85[q]))==lower[q]["r85"] and list(map(identity,v589[q]))==lower[q]["v589"]
        seen = {s for s,k,raw in pool}
        missing[q] = [s for s in current[q] if s not in seen]
    extras = extra_readouts(queries(R80_CACHE/"queries.parquet"),missing)
    actions = {}
    th = thresholds()
    for q,cur in current.items():
        keys = list(map(identity,cur))
        excluded = set(keys+lower[q]["v589"]+lower[q]["r85"])
        a = assignment(pools[q],v589[q],cur,keys,excluded,extras[q],th)
        for act in a.values():
            replace(keys,act)
        actions[q] = dict(base=keys,v589=lower[q]["v589"],actions=a)
    file = WORK/"actual_actions.json"
    save(file,actions)
    save(RESULTS/"actual_lock.json",dict(actions=sha(file),parent=sha(WORK86/"v589_confirmed_actions.json"),
         verification=sha(RESULTS/"transfer_lock.json"),utc=now()))
    # Actions for every candidate list have been sealed. The reserve is now eligible for scoring.
    assert read(R80/"panel.json")["truth"]==sha(R80_CACHE/"evaluation_only.csv")
    records = []
    for t in pd.read_csv(R80_CACHE/"evaluation_only.csv").itertuples(index=False):
        row = actions[t.query]
        r = dict(query=t.query,key=t.key,source=t.source,scaffold=t.scaffold,
                 reserve=not t.known_prior_scaffold and bucket("R80|reserve",int(t.scaffold))<128,
                 original=rank(row["v589"],t.key),r86=rank(row["base"],t.key))
        for arm,a in row["actions"].items():
            r[arm] = rank(replace(row["base"],a),t.key)
            r["changed_"+arm] = a is not None
        records.append(r)
    frame = pd.DataFrame(records)
    prior = pd.read_csv(R86/"results/v589_por_molecula.csv").set_index("query")
    aligned = frame.set_index("query").loc[prior.index]
    assert len(frame)==500 and frame.reserve.sum()==199 and np.array_equal(aligned.r86,prior.r86) and np.array_equal(aligned.original,prior.v589)
    def stats(group):
        out = dict(n=len(group),scaffolds=group.scaffold.nunique())
        for ref,arm in (("r86","guard"),("original","guard"),("two_next","guard"),("r86","contrast"),("r86","two_next")):
            a,b = group[ref],group[arm]
            d = reciprocal(b)-reciprocal(a)
            out[arm+"_vs_"+ref] = dict(mrr=float(reciprocal(b).mean()),delta=float(d.mean()),ci95=paired_ci(d,group.scaffold),
                changes=int(group["changed_"+arm].sum()),added=int((a.eq(0)&b.gt(0)).sum()),expelled=int((a.gt(0)&b.eq(0)).sum()),
                demoted=int((a.gt(0)&b.gt(a)).sum()))
        return out
    hold = frame.loc[frame.reserve]
    frame.to_csv(RESULTS/"v589_por_molecula.csv",index=False,lineterminator="\n")
    save(RESULTS/"v589_results.json",dict(reserve=stats(hold),by_source={s:stats(g) for s,g in hold.groupby("source")},
         all=stats(frame),locked_actions=sha(file),leaderboard=False))


def wait_and_apply():
    state = RESULTS/"confirmation_state.json"
    save(state,dict(phase="ESPERANDO_LISTAS_V589",pid=os.getpid(),utc=now(),lock=sha(RESULTS/"transfer_lock.json")))
    needed = (R86/"results/v589_results.json",R86/"results/v589_actions_lock.json",WORK86/"v589_confirmed_actions.json")
    while not all(f.exists() for f in needed):
        if read(R86/"results/confirmation_state.json")["phase"]=="REQUIERE_REVISION":
            raise RuntimeError("El productor R86 requiere revisión")
        time.sleep(50)
    confirm()
    save(state,dict(phase="EVALUADO",pid=os.getpid(),utc=now(),result=sha(RESULTS/"v589_results.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("check","follow"))
    torch.set_float32_matmul_precision("highest")
    stage = parser.parse_args().stage
    if stage=="check":
        check_and_lock()
    else:
        try:
            wait_and_apply()
        except Exception as exc:
            save(RESULTS/"confirmation_state.json",dict(phase="REQUIERE_REVISION",detail=repr(exc),utc=now()))
            raise

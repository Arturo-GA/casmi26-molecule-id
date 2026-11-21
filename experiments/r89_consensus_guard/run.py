"""Open the new reference identities only after the challenger and all eviction slots are sealed."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from config import CACHE85, EXP, PREV_RESULTS, PREV_WORK, RESULTS, WORK, WORK86, read, save, sha
from common import R80_CACHE, bucket
from compare import rank, reciprocal
from experiments.r86_inverse_fingerprint.run import paired_ci


def evaluate():
    lock = read(RESULTS/"lock.json")
    assert lock["guard"]==sha(EXP/"guard.py") and lock["producer"]==sha(EXP/"blind.py") and lock["protocol"]==sha(EXP/"PROTOCOL.txt")
    assert lock["predictions"]==sha(WORK/"blind.json") and lock["prior_calibration"]==sha(PREV_RESULTS/"calibration.json")
    actions = read(WORK/"blind.json")
    labels = pd.read_csv(WORK/"answers.csv")
    assert read(RESULTS/"panel.json")["truth"]==sha(WORK/"answers.csv") and labels.scaffold.is_unique and labels.key.is_unique
    for path in (R80_CACHE/"evaluation_only.csv",CACHE85/"reference_truth.csv",CACHE85/"stress_truth.csv",WORK86/"fresh_truth.csv",PREV_WORK/"hold_truth.csv"):
        prev = pd.read_csv(path,usecols=["key","scaffold"])
        assert set(labels.key).isdisjoint(prev.key) and set(labels.scaffold).isdisjoint(prev.scaffold)
    assert all(bucket("R81R82|scaffold",int(sc))<38 for sc in labels.scaffold)
    assert len(labels)==1600 and len(set(actions)-set(labels["query"]))==lock["baseline_queries_replayed"]
    records = []
    arms = ("two_next","contrast","guard")
    for t in labels.itertuples(index=False):
        r = actions[t.query]
        keys = r["keys"]
        base = [keys[i] for i in r["base"]]
        assert len(keys)==len(set(keys))<=256 and len(set(base))==len(base)<=25
        row = dict(query=t.query,scaffold=t.scaffold,key=t.key,in_pool=t.key in keys,r86=rank(base,t.key))
        for arm in arms:
            a = r[arm]
            listing = list(base)
            if a is not None:
                j,i = a
                assert 10<=j<len(base) and r["base"][j]<25<=i and keys[i] not in base
                listing[j] = keys[i]
                assert listing[:10]==base[:10] and all(n==j or value==base[n] for n,value in enumerate(listing))
            row[arm] = rank(listing,t.key)
            row["changed_"+arm] = a is not None
            row["added_"+arm] = keys[a[1]] if a is not None else ""
            row["removed_"+arm] = base[a[0]] if a is not None else ""
            row["slot_"+arm] = a[0]+1 if a is not None else 0
        if r["guard"] is not None:
            assert r["contrast"] is not None and r["guard"][1]==r["contrast"][1]
        records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS/"por_molecula.csv",index=False,lineterminator="\n")
    bef = frame.r86.to_numpy()
    out = {}
    for arm in arms:
        aft = frame[arm].to_numpy()
        d = reciprocal(aft)-reciprocal(bef)
        risk = int((frame["changed_"+arm]&frame.r86.gt(0)).sum())
        lost = int(((aft==0)&(bef>0)).sum())
        out[arm] = dict(changes=int(frame["changed_"+arm].sum()),at_risk=risk,added=int(((bef==0)&(aft>0)).sum()),expelled=lost,
                        demoted=int(((aft>bef)&(bef>0)).sum()),top25=int((aft>0).sum()),mrr=float(reciprocal(aft).mean()),
                        delta=float(d.mean()),ci95=paired_ci(d,frame.scaffold),
                        upper95_eviction=float(beta.ppf(.95,lost+1,risk-lost)) if risk>lost else (1. if risk else None))
        assert out[arm]["demoted"]==0
    previous_rescue = frame.r86.eq(0)&frame.contrast.gt(0)
    kept = int((previous_rescue&frame.guard.gt(0)).sum())
    safe = out["guard"]
    versus = reciprocal(frame.guard)-reciprocal(frame.two_next)
    case = actions["X87_0864"]
    historical = pd.read_csv(PREV_RESULTS/"por_molecula.csv").set_index("query").loc["X87_0864"]
    old_list = [case["keys"][i] for i in case["base"]]
    new = list(old_list)
    if case["guard"] is not None:
        j,i = case["guard"]
        new[j] = case["keys"][i]
    recall = kept/max(1,int(previous_rescue.sum()))
    passes = safe["expelled"]==safe["demoted"]==0 and safe["added"]>=3 and recall>=.70 and safe["ci95"][0]>0
    result = dict(n=len(frame),scaffolds=frame.scaffold.nunique(),in_pool=int(frame.in_pool.sum()),r86_mrr=float(reciprocal(bef).mean()),
        r86_top25=int((bef>0).sum()),arms=out,retained_contrast_rescues=kept,fraction_retained=recall,
        old_expulsions_prevented=int((frame.r86.gt(0)&frame.contrast.eq(0)&frame.guard.gt(0)).sum()),
        different_expulsions=int((frame.r86.gt(0)&frame.contrast.gt(0)&frame.guard.eq(0)).sum()),
        versus_two=dict(delta=float(versus.mean()),ci95=paired_ci(versus,frame.scaffold)),passes=bool(passes),
        earlier_loss_replay=dict(query="X87_0864",r86=int(historical.r86),r87=int(historical.contrast),
            r89=rank(new,historical.key),new_slot=(case["guard"][0]+1 if case["guard"] else None),
            percentiles=case["historic_percentiles_at_original_eviction"]),
        actions=sha(WORK/"blind.json"),checked_lists=len(frame)*4,per_query=sha(RESULTS/"por_molecula.csv"))
    save(RESULTS/"metrics.json",result)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",result)
    print("R89",safe,"R87",out["contrast"],"comparador",out["two_next"],"pasa",passes,flush=True)


if __name__=="__main__":
    evaluate()

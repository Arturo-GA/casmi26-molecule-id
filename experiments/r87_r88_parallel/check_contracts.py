"""Verify each molecule, frozen comparison group, intervention and concurrent CUDA run."""
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from inputs import CACHE85, HERE, RESULTS, WORK, WORK86, read, save, sha
from common import R80_CACHE, bucket
from predict import INPUT_COLUMNS


def main():
    m = read(RESULTS/"metrics.json")
    seal = read(RESULTS/"decisions_lock.json")
    cfg = read(RESULTS/"calibration.json")
    panel = read(RESULTS/"panel.json")
    assert seal["predictions"]==sha(WORK/"hold_actions.json") and seal["calibration"]==sha(RESULTS/"calibration.json")
    assert seal["program"]==sha(HERE/"benchmark.py") and m["decisions"]==sha(RESULTS/"decisions_lock.json")
    assert cfg["protocol"]==panel["protocol"]==sha(HERE/"PROTOCOL.txt") and cfg["primary"]==m["primary"]
    assert panel["truth"]==sha(WORK/"hold_truth.csv") and m["per_query"]==sha(RESULTS/"por_molecula.csv")
    assert set(pq.read_schema(WORK/"hold_queries.parquet").names)==INPUT_COLUMNS
    results = pd.read_csv(RESULTS/"por_molecula.csv").set_index("query")
    labels = pd.read_csv(WORK/"hold_truth.csv").set_index("query")
    assert labels.scaffold.is_unique and len(results)==len(labels)==panel["scaffolds"]==1200
    cold = set(labels.scaffold)
    assert all(bucket("R81R82|scaffold",int(s))<38 for s in cold)
    for path in (R80_CACHE/"evaluation_only.csv",CACHE85/"reference_truth.csv",CACHE85/"stress_truth.csv",WORK86/"fresh_truth.csv"):
        older = pd.read_csv(path,usecols=["scaffold","key"])
        assert cold.isdisjoint(older.scaffold) and set(labels.key).isdisjoint(older.key)
    cases = read(WORK/"benchmark.json")
    actions = read(WORK/"hold_actions.json")
    assert set(actions)==set(labels.index)==set(results.index)
    for q,row in actions.items():
        here = cases[q]
        keys = here["keys"]
        before = [keys[i] for i in here["base"]]
        key = labels.at[q,"key"]
        assert len(keys)==len(set(keys))<=256
        assert len(before)==len(set(before))<=25
        for arm,action in {"r86":None,**row}.items():
            after = list(before)
            if action is not None:
                slot, index = action
                assert 10<=slot<len(before) and here["base"][slot]<25<=index and keys[index] not in before
                assert results.at[q,"removed_"+arm]==after[slot] and results.at[q,"added_"+arm]==keys[index]
                after[slot] = keys[index]
                assert after[:10]==before[:10] and all(i==slot or x==before[i] for i,x in enumerate(after))
            assert results.at[q,arm]==(after.index(key)+1 if key in after else 0)
    for arm,z in m["results"].items():
        rank = results[arm]
        assert rank.gt(0).sum()==z["top25"] and abs((1./rank.replace(0,np.inf)).mean()-z["mrr"])<1.e-12
        assert ((results.r86.gt(0)) & rank.eq(0)).sum()==z["expelled"]
    train = [read(RESULTS/(a+"_training.json")) for a in ("contrast","peaks")]
    times = lambda name:[datetime.fromisoformat(v[name]) for v in train]
    overlap = (min(times("end"))-max(times("start"))).total_seconds()
    assert overlap>0 and train[0]["pid"]!=train[1]["pid"] and train[0]["device"]==train[1]["device"]
    assert all(r["peak_mib"]>0 and r["cuda_elapsed_seconds"]>0 and r["weights"]==sha(WORK/(r["arm"]+".pt"))
               and r["best_epoch"]==np.argmin(r["validation_history"])+1 for r in train)
    scoring = [read(RESULTS/(a+"_scores.json")) for a in ("contrast","peaks")]
    scoring_overlap = (min(datetime.fromisoformat(r["end"]) for r in scoring)-
                       max(datetime.fromisoformat(r["start"]) for r in scoring)).total_seconds()
    assert scoring_overlap>0 and scoring[0]["pid"]!=scoring[1]["pid"]
    save(RESULTS/"verification.json",dict(queries=len(labels),lists_verified=len(labels)*6,
         independent_scaffolds=len(cold),concurrent_training_seconds=round(overlap,3),
         concurrent_scoring_jobs_seconds=round(scoring_overlap,3),device=train[0]["device"],report=sha(RESULTS/"metrics.json")))
    print("Verificadas",len(labels)*6,"listas y dos procesos CUDA con",round(overlap,2),"s de solapamiento",flush=True)


if __name__=="__main__":
    main()

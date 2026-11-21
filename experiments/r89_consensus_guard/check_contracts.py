"""Independently reconstruct ranks and verify the frozen decision rule and its V589 adapter."""
import numpy as np
import pandas as pd

from config import EXP, RESULTS, WORK, read, save, sha


def main():
    trial = read(RESULTS/"metrics.json")
    lock = read(RESULTS/"lock.json")
    adapter = read(RESULTS/"transfer_lock.json")
    assert lock["predictions"]==trial["actions"]==sha(WORK/"blind.json")
    assert trial["per_query"]==sha(RESULTS/"por_molecula.csv") and adapter["pins"]["validation"]==sha(RESULTS/"metrics.json")
    assert adapter["pins"]["guard"]==sha(EXP/"guard.py") and adapter["pins"]["implementation"]==sha(EXP/"transfer.py")
    truths = pd.read_csv(WORK/"answers.csv").set_index("query")
    frame = pd.read_csv(RESULTS/"por_molecula.csv").set_index("query")
    bank = read(WORK/"blind.json")
    assert set(truths.index)==set(frame.index) and frame.scaffold.is_unique and len(frame)==trial["n"]==1600
    for q,key in truths.key.items():
        row = bank[q]
        keys = row["keys"]
        initial = [keys[i] for i in row["base"]]
        for arm in ("r86","guard","contrast","two_next"):
            result = list(initial)
            if arm!="r86" and row[arm] is not None:
                slot,index = row[arm]
                assert slot>=10 and index>=25 and keys[index] not in initial
                assert frame.at[q,"removed_"+arm]==result[slot] and frame.at[q,"added_"+arm]==keys[index]
                result[slot] = keys[index]
            assert frame.at[q,arm]==(result.index(key)+1 if key in result else 0)
    for arm,values in trial["arms"].items():
        before,after = frame.r86,frame[arm]
        assert int((before.eq(0)&after.gt(0)).sum())==values["added"] and int((before.gt(0)&after.eq(0)).sum())==values["expelled"]
        assert abs((1./after.replace(0,np.inf)).mean()-values["mrr"])<1.e-12
    save(RESULTS/"verification.json",dict(scaffolds=len(frame),lists=4*len(frame),adapter_checks=adapter["adapter_decisions_checked"],
         metrics=sha(RESULTS/"metrics.json"),truth=sha(WORK/"answers.csv"),actions=lock["predictions"]))
    print("Listas independientes",4*len(frame),"decisiones de traslado",adapter["adapter_decisions_checked"])


if __name__=="__main__":
    main()

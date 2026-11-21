"""Reconstruct every reported outcome from the sealed candidates and slot changes."""
import numpy as np
import pandas as pd

from shared import CACHE85, EXP, R85, RESULTS, WORK, read, save, sha
from common import R80_CACHE, bucket
from predict import INPUT_COLUMNS
import pyarrow.parquet as pq


def main():
    sealed = read(RESULTS/"decisions_lock.json")
    evidence = read(RESULTS/"evidence_lock.json")
    train = read(RESULTS/"training.json")
    panel = read(RESULTS/"panel.json")
    summary = read(RESULTS/"metrics.json")
    assert sealed["actions"] == sha(WORK/"fresh_actions.json") and sealed["calibration"] == sha(RESULTS/"calibration.json")
    assert sealed["evidence"] == sha(RESULTS/"evidence_lock.json") and summary["lock"] == sha(RESULTS/"decisions_lock.json")
    assert sealed["protocol"] == evidence["protocol"] == train["protocol"] == panel["protocol"] == sha(EXP/"PROTOCOL.txt")
    assert sealed["scorer"] == sha(EXP/"run.py") and evidence["generator"] == sha(EXP/"evidence.py")
    assert train["trainer"] == sha(EXP/"train.py") and train["model"] == sha(WORK/"fingerprint.pt")
    assert train["device"] == "NVIDIA GeForce RTX 5070 Ti" and min(train["validation_loss"]) == train["validation_loss"][train["best_epoch"]-1]
    assert set(pq.read_schema(WORK/"fresh_queries.parquet").names) == INPUT_COLUMNS
    assert panel["queries"] == sha(WORK/"fresh_queries.parquet") and panel["truth"] == sha(WORK/"fresh_truth.csv")
    assert evidence["fresh"] == sha(WORK/"fresh_evidence.json") and summary["per_query"] == sha(RESULTS/"por_molecula.csv")
    actions = read(WORK/"fresh_actions.json")
    records = read(WORK/"fresh_evidence.json")
    labels = pd.read_csv(WORK/"fresh_truth.csv").set_index("query")
    measured = pd.read_csv(RESULTS/"por_molecula.csv").set_index("query")
    assert set(labels.index) == set(actions) == set(records) == set(measured.index)
    groups = set(labels.scaffold)
    for path in (R80_CACHE/"evaluation_only.csv", CACHE85/"reference_truth.csv", CACHE85/"stress_truth.csv"):
        assert groups.isdisjoint(pd.read_csv(path, usecols=["scaffold"]).scaffold)
    assert len(groups) == len(labels) and all(bucket("R81R82|scaffold", int(s)) < 38 for s in groups)
    for q, action in actions.items():
        row, key = records[q], labels.at[q,"key"]
        catalogue = row["keys"]
        baseline = [catalogue[i] for i in row["base"]]
        assert len(catalogue) == len(set(catalogue)) <= 256 and len(baseline) <= 25
        for arm, slot_change in {"r85":None, **action}.items():
            listing = list(baseline)
            if slot_change is not None:
                slot, idx = slot_change
                old, new = listing[slot], catalogue[idx]
                assert slot >= 10 and old in catalogue[:25] and new not in baseline and idx >= 25
                listing[slot] = new
                assert measured.at[q, "added_"+arm] == new and measured.at[q, "removed_"+arm] == old
                assert listing[:10] == baseline[:10] and len(set(listing)) == len(listing)
                assert all(listing[i] == k for i,k in enumerate(baseline) if i != slot)
            pos = listing.index(key)+1 if key in listing else 0
            assert measured.at[q, arm] == pos
    for name in ("r85", "r86", "two", "swapped"):
        rr = measured[name].replace(0, np.inf).rdiv(1.).mean()
        expected = summary["all"]["r85_mrr"] if name=="r85" else summary["all"][name]["mrr"]
        assert abs(rr-expected) < 1e-12
    save(RESULTS/"verification.json", dict(status="VERIFICADO", queries=len(labels), distinct_scaffolds=len(groups),
         checked_lists=4*len(labels), new_checkpoint=train["model"], predictions=sealed["actions"], report=sha(RESULTS/"metrics.json")))
    print("Listas y puestos verificados", 4*len(labels))


if __name__ == "__main__":
    main()

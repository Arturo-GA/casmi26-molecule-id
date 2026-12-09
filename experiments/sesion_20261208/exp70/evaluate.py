"""Evaluate all 36 frozen predictions, including any unavailable model windows."""

from collections import defaultdict
import json
from statistics import mean

from cohort import HERE, ROOT, first


def rank(keys, truth):
    return keys.index(truth) + 1 if truth in keys else 0


def rr(r):
    return 1 / r if r else 0.0


def summarize(rows):
    arms = {}
    for arm in rows[0]["ranks"]:
        metrics = {}
        for policy in ("tail", "head"):
            pairs = [(r["base"], r["ranks"][arm][policy]) for r in rows]
            metrics[policy] = dict(rescued=sum(a == 0 and b > 0 for a,b in pairs),
                lost=sum(a > 0 and b == 0 for a,b in pairs), top1_gained=sum(a != 1 and b == 1 for a,b in pairs),
                top1_lost=sum(a == 1 and b != 1 for a,b in pairs), changed_lists=sum(r["changed"][arm][policy] for r in rows),
                delta_mrr=mean(rr(b)-rr(a) for a,b in pairs))
        arms[arm] = metrics
    return dict(n=len(rows), misses=sum(r["base"] == 0 for r in rows), base_mrr=mean(rr(r["base"]) for r in rows),
                coverage={m:sum(r["available"][m] for r in rows) for m in ("iceberg","glacier")}, arms=arms)


def main():
    path = HERE / "freeze.json"
    sealed = first.read(path)
    assert sealed["protocol"] == first.sha(HERE / "PROTOCOL.md")
    assert all(first.sha(HERE/file) == digest for file,digest in sealed["sources"].items())
    rows = defaultdict(list)
    for panel in ("rypar", "ciead", "myco"):
        for label in first.read(ROOT / first.PANELS[panel] / "labels.json"):
            mid = label["molecule_id"]
            if mid not in sealed["rows"]:
                continue
            pred = sealed["rows"][mid]
            assert pred["panel"] == panel
            truth = label["truth_metric_key"]
            base = pred["base"]
            ranks = {arm:{k:rank(v[k], truth) for k in ("head","tail")} for arm,v in pred["arms"].items()}
            changes = {arm:{k:base != v[k] for k in ("head","tail")} for arm,v in pred["arms"].items()}
            rows[panel].append(dict(mid=mid, name=label["name"], available=pred["available"],
                                    base=rank(base,truth), ranks=ranks, changed=changes))
    assert all(len(g) == 12 for g in rows.values())
    joint = sum(rows.values(), [])
    out = {p:summarize(g) for p,g in dict(rows, all=joint).items()}
    (HERE / "results.json").write_text(json.dumps(dict(summary=out, rows=rows, seal=first.sha(path)), indent=2), encoding="utf8")
    print(json.dumps(out["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()

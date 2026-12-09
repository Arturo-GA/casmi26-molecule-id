"""Score only the promotions sealed by head.py."""

import json
from collections import defaultdict

import numpy as np

from evaluate import rank
from rank_compared import HERE, ROOT, first


def main():
    path = HERE / "head_freeze.json"
    data = first.read(path)
    assert data["protocol"] == first.sha(HERE / "HEAD_PROTOCOL.md")
    assert data["sources"] == first.sha(HERE / "freeze.json")
    labels = {}
    for panel, folder in first.PANELS.items():
        labels.update({r["molecule_id"]: r["truth_metric_key"] for r in first.read(ROOT / folder / "labels.json")})
    out = defaultdict(list)
    names = set()
    for mid, pred in data["rows"].items():
        base = pred["base"]
        row = dict(mid=mid, base=rank(base, labels[mid]), panel=pred["panel"])
        for arm, k in pred["promotions"].items():
            names.add(arm)
            ordered = [k] + [c for c in base if c != k] if k is not None else base
            row[arm] = rank(ordered, labels[mid])
            row[arm + "_fired"] = k is not None
        out[pred["panel"]].append(row)
    all_rows = [r for rows in out.values() for r in rows]
    groups = dict(out, all=all_rows, three_native_replays=[r for r in all_rows if r["panel"] != "mfsa"])
    result = {}
    for group, rows in groups.items():
        result[group] = {}
        for arm in sorted(names):
            before = np.array([r["base"] for r in rows])
            after = np.array([r[arm] for r in rows])
            gains = int(((before != 1) & (after == 1)).sum())
            losses = int(((before == 1) & (after != 1)).sum())
            delta = 1 / np.where(after > 0, after, np.inf) - 1 / np.where(before > 0, before, np.inf)
            result[group][arm] = dict(n=len(rows), changed=sum(r[arm + "_fired"] for r in rows),
                                       gains=gains, losses=losses, delta_mrr=float(delta.mean()))
    (HERE / "head_results.json").write_text(json.dumps(dict(summary=result, rows=all_rows,
                seal=first.sha(path)), indent=2), encoding="utf8")
    print(result["all"], flush=True)


if __name__ == "__main__":
    main()

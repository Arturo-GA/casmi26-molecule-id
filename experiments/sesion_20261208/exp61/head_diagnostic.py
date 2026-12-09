"""Secondary prespecified first-place test of Atlas and Full1 agreement."""
import json
from pathlib import Path
from statistics import mean
import sys

from prepare import HERE, PANELS, ROOT, read, sha


def head(base, scores):
    # A single concrete vote from each of two observations and an existing place 2–5.
    chosen = [k for k in base[1:5] if scores.get("ranks", {}).get(k) == 1
              and scores.get("fp_ranks", {}).get(k) == 1]
    return chosen[0] if len(chosen) == 1 else None


def run(extended):
    seal_path = HERE / ("extended_freeze.json" if extended else "prediction_freeze.json")
    folder = HERE / ("extended" if extended else "blind")
    seal = read(seal_path)
    predictions = {}
    for panel, cases in read(HERE / "cohort.json").items():
        for mid, row in cases.items():
            f = panel + "_" + mid + ".json"
            assert sha(folder / f) == seal["files"][f]
            scores = read(folder / f)
            predictions[mid] = {"panel": panel, "base": row["base"],
                                **{arm: head(row["base"], scores.get(arm, {})) for arm in ("real", "donor")}}
    dest = folder.parent / (folder.name + "_head_predictions.json")
    dest.write_text(json.dumps(dict(rule=sha(Path(__file__)), predictions=predictions)), encoding="utf8")
    pairs = []
    for panel, location in PANELS.items():
        labels = read(ROOT / location / "labels.json")
        for row in labels:
            mid = row["molecule_id"]
            if mid not in predictions or predictions[mid]["panel"] != panel:
                continue
            p = predictions[mid]
            truth = row["truth_metric_key"]
            base = p["base"]
            obs = dict(panel=panel, mid=mid, base=base.index(truth) + 1 if truth in base else 0)
            for arm in ("real", "donor"):
                k = p[arm]
                after = [k] + [v for v in base if v != k] if k else base
                obs[arm] = after.index(truth) + 1 if truth in after else 0
                obs[arm + "_changed"] = bool(k)
            pairs.append(obs)
    assert len(pairs) == len(predictions) == sum(v["count"] for v in read(HERE / "freeze.json")["panels"].values())
    rr = lambda r: 1/r if r else 0
    result = {}
    for arm in ("real", "donor"):
        result[arm] = dict(changed=sum(r[arm + "_changed"] for r in pairs),
            gained=sum(r["base"] != 1 and r[arm] == 1 for r in pairs),
            lost=sum(r["base"] == 1 and r[arm] != 1 for r in pairs),
            delta_mrr=mean(rr(r[arm]) - rr(r["base"]) for r in pairs))
    out = HERE / (folder.name + "_head_results.json")
    out.write_text(json.dumps(dict(summary=result, rows=pairs, predictions=sha(dest)), indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    run(sys.argv[1:] == ["extended"])

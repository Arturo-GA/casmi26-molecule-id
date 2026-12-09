"""Unblind only after all selected queries have a frozen decision or abstention."""
from collections import Counter
import json
from statistics import mean
import sys

from prepare import HERE, PANELS, ROOT, formula, read, sha


def rank(candidates, truth):
    return candidates.index(truth) + 1 if truth in candidates else 0


def rr(value):
    return 1 / value if value else 0.0


def measure(rows):
    outcome = {}
    for name in ("consensus", "donor", "atlas"):
        changed = [r for r in rows if r[name + "_insert"]]
        outcome[name] = dict(changed=len(changed),
            rescued=sum(not r["base"] and bool(r[name]) for r in rows),
            lost=sum(bool(r["base"]) and not r[name] for r in rows),
            delta_mrr=mean(rr(r[name]) - rr(r["base"]) for r in rows))
    missing = [r for r in rows if not r["base"]]
    return dict(n=len(rows), baseline_misses=len(missing),
                complete=sum(r["state"] == "complete" for r in rows),
                missed_window_complete=sum(r["state"] == "complete" for r in missing),
                true_formula=sum(r["formula_correct"] for r in rows),
                missing_true_formula=sum(r["formula_correct"] for r in missing),
                in_atlas=sum(bool(r["atlas_rank"]) for r in rows),
                missing_in_atlas=sum(bool(r["atlas_rank"]) for r in missing),
                missing_atlas_top25=sum(0 < r["atlas_rank"] <= 25 for r in missing),
                states=dict(Counter(r["state"] for r in rows)), arms=outcome)


def run(extended=False):
    seal_path = HERE / ("extended_freeze.json" if extended else "prediction_freeze.json")
    folder = HERE / ("extended" if extended else "blind")
    seal = read(seal_path)
    assert seal["cohort"] == sha(HERE / "cohort.json")
    assert seal["code"] == sha(HERE / "rank_atlas.py")
    for f, digest in seal["files"].items():
        assert sha(folder / f) == digest
    all_rows, results = [], {}
    for panel, cases in read(HERE / "cohort.json").items():
        labels = {v["molecule_id"]: v for v in read(ROOT / PANELS[panel] / "labels.json")}
        rows = []
        for mid, case in cases.items():
            f = panel + "_" + mid + ".json"
            assert f in seal["files"]
            decision = read(folder / f)
            label = labels[mid]
            target = label["truth_metric_key"]
            original = case["base"]
            real, donor = [decision.get(k, {}) for k in ("real", "donor")]
            row = dict(mid=mid, panel=panel, name=label["name"], state=decision["state"],
                       formula=case["formula"], sign=case["sign"],
                       formula_correct=case["formula"] == formula(label["smiles"])[0],
                       base=rank(original, target), atlas_rank=real.get("ranks", {}).get(target, 0),
                       donor_atlas_rank=donor.get("ranks", {}).get(target, 0),
                       fp_rank=real.get("fp_ranks", {}).get(target, 0),
                       identities=len(real.get("ranks", {})))
            for name, k in (("consensus", real.get("consensus")), ("atlas", real.get("atlas")),
                            ("donor", donor.get("consensus"))):
                assert k is None or k not in original
                updated = original[:24] + [k] if k else original
                row[name] = rank(updated, target)
                row[name + "_insert"] = k
            rows.append(row)
        all_rows.extend(rows)
        results[panel] = measure(rows)
    results["all"] = measure(all_rows)
    result = dict(predictions_sha256=sha(seal_path), summary=results, rows=all_rows)
    (HERE / ("extended_results.json" if extended else "results.json")).write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(sys.argv[1:] == ["extended"])

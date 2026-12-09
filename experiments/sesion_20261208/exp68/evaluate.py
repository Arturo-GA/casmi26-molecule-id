"""Evaluate sealed two-atlas insertions using the canonical competition identities."""

from pathlib import Path
import json

import numpy as np

from rank_compared import HERE, ROOT, first


def rank(candidates, key):
    return candidates.index(key) + 1 if key in candidates else 0


def summary(rows):
    base = np.array([r["base"] for r in rows])
    def rr(x):
        return 1 / np.where(x > 0, x, np.inf)
    arms = {}
    for arm in ("real_ice", "real_glacier", "real_consensus", "donor_ice", "donor_glacier", "donor_consensus"):
        pos = np.array([r[arm] for r in rows])
        arms[arm] = dict(rescued=int(((base == 0) & (pos > 0)).sum()), lost=int(((base > 0) & (pos == 0)).sum()),
                         mrr=float(rr(pos).mean()), delta=float((rr(pos) - rr(base)).mean()),
                         changed=sum(bool(r["changes"][arm]) for r in rows))
    return dict(n=len(rows), missed=int((base == 0).sum()), base_mrr=float(rr(base).mean()), arms=arms,
                glacier_covered=sum(r["glacier_covered"] for r in rows),
                correct_in_glacier=sum(r["glacier_rank"] > 0 for r in rows))


def main():
    seal = first.read(HERE / "freeze.json")
    assert first.sha(HERE / "PROTOCOL.md") == seal["protocol"]
    names = {}
    for panel, folder in first.PANELS.items():
        names.update({(panel, x["molecule_id"]): x for x in first.read(ROOT / folder / "labels.json")})
    rows = []
    for name, digest in seal["files"].items():
        path = HERE / "blind" / name
        assert first.sha(path) == digest
        group = first.read(path)
        for mid, predictions in group["rows"].items():
            p = predictions["panel"]
            truth = names[p, mid]["truth_metric_key"]
            assert first.key(names[p, mid]["smiles"]) == truth
            base = predictions["base"]
            row = dict(panel=p, mid=mid, name=names[p, mid]["name"], base=rank(base, truth),
                       sign=predictions["sign"], changes={}, glacier_covered=group["glacier_state"] == "complete",
                       glacier_rank=predictions["real"]["grank"].get(truth, 0),
                       donor_glacier_rank=predictions["donor"]["grank"].get(truth, 0))
            for mode in ("real", "donor"):
                for arm in ("ice", "glacier", "consensus"):
                    added = predictions[mode][arm]
                    assert not set(base).intersection(added) and len(added) == len(set(added)) <= 3
                    final = base[:25 - len(added)] + added
                    row[f"{mode}_{arm}"] = rank(final, truth)
                    row["changes"][f"{mode}_{arm}"] = added
            rows.append(row)
    assert len(rows) == len({r["mid"] for r in rows}) == 52
    result = {"all": summary(rows), "three_native_replays": summary([r for r in rows if r["panel"] != "mfsa"])}
    for panel in first.PANELS:
        result[panel] = summary([r for r in rows if r["panel"] == panel])
    (HERE / "results.json").write_text(json.dumps(dict(summary=result, rows=rows, freeze=first.sha(HERE / "freeze.json")), indent=2), encoding="utf8")
    for panel, s in result.items():
        print(panel, s["n"], s["missed"], [(arm, v["rescued"], v["lost"], round(v["delta"], 6)) for arm, v in s["arms"].items()], flush=True)


if __name__ == "__main__":
    main()

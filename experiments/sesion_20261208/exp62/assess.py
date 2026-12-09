"""Score the frozen confirmation lists against their external identities."""
from statistics import mean

from challenge import HERE, ROOT, first, save


def rank(keys, target):
    return keys.index(target) + 1 if target in keys else 0


def summarize(rows):
    arms = {}
    rr = lambda k: 1 / k if k else 0.0
    for name in ("atlas", "donor", "consensus", "donor_consensus"):
        gains = [r["name"] for r in rows if not r["base"] and r[name]]
        losses = [r["name"] for r in rows if r["base"] and not r[name]]
        arms[name] = dict(changes=sum(bool(r[name + "_keys"]) for r in rows),
                          rescued=len(gains), lost=len(losses), gained_names=gains, lost_names=losses,
                          delta_mrr=mean(rr(r[name]) - rr(r["base"]) for r in rows))
    misses = [r for r in rows if not r["base"]]
    return dict(n=len(rows), completed=sum(r["complete"] for r in rows),
                missed=len(misses), correct_formula=sum(r["formula_correct"] for r in rows),
                missed_in_catalogue=sum(bool(r["raw_rank"]) for r in misses),
                missed_top25=sum(0 < r["raw_rank"] <= 25 for r in misses),
                missed_donor_top25=sum(0 < r["donor_rank"] <= 25 for r in misses), arms=arms)


def run():
    seal = first.read(HERE / "prediction_freeze.json")
    assert first.sha(HERE / "cohort.json") == seal["cohort"] and first.sha(HERE / "rank.py") == seal["code"]
    rows, sources = [], {}
    for panel, cases in first.read(HERE / "cohort.json").items():
        labels = {r["molecule_id"]:r for r in first.read(ROOT / first.PANELS[panel] / "labels.json")}
        group = []
        for mid, q in cases.items():
            f = HERE / "blind" / (panel + "_" + mid + ".json")
            assert first.sha(f) == seal["files"][f.name]
            out = first.read(f)
            truth = labels[mid]["truth_metric_key"]
            base = q["base"]
            real, donor = out.get("real", {}), out.get("donor", {})
            row = dict(panel=panel, mid=mid, name=labels[mid]["name"], base=rank(base, truth),
                  complete=out["state"]=="complete", sign=q["sign"], formula=q["formula"],
                  formula_correct=q["formula"] == first.formula(labels[mid]["smiles"])[0],
                  raw_rank=real.get("ranks", {}).get(truth, 0), donor_rank=donor.get("ranks", {}).get(truth, 0),
                  n_candidates=len(real.get("ranks", {})))
            for name, picks in (("atlas", real.get("inserted", [])), ("donor", donor.get("inserted", [])),
                                ("consensus", [real["consensus"]] if real.get("consensus") else []),
                                ("donor_consensus", [donor["consensus"]] if donor.get("consensus") else [])):
                assert len(set(picks)) == len(picks) and not set(base).intersection(picks)
                after = base[:25-len(picks)] + picks
                row[name] = rank(after, truth)
                row[name + "_keys"] = picks
            group.append(row)
        rows.extend(group)
        sources[panel] = summarize(group)
    assert len(rows) == len(seal["files"])
    sources["all"] = summarize(rows)
    sources["other_collections"] = summarize([r for r in rows if r["panel"] != "mfsa"])
    save(HERE / "results.json", dict(summary=sources, rows=rows, seal=first.sha(HERE / "prediction_freeze.json")))
    for panel, s in sources.items():
        print(panel, s["n"], s["missed"], {a:(v["rescued"], v["lost"], round(v["delta_mrr"], 6)) for a, v in s["arms"].items()})


if __name__ == "__main__":
    run()

"""Freeze all FLARE scores before reading structures and evaluate against both exact baselines."""
from pathlib import Path
from functools import lru_cache
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"exp03"), str(ROOT/"exp15")]
from audit_lists import PANELS, digest
from evaluate_rescues import key, rank, summarize


def parity():
    local = HERE / "fixture_dense_cuda.npz"
    remote = next(iter(sorted(HERE.glob("fixture_native_*.npz"))), None)
    if remote is None:
        raise FileNotFoundError("The native DGL fixture is pending")
    with np.load(local) as a, np.load(remote) as b:
        assert set(a.files) == set(b.files) and a["scores"].shape == (6,)
        deltas = {k: float(np.max(np.abs(a[k]-b[k]))) for k in a.files}
        for k in a.files:
            np.testing.assert_allclose(a[k],b[k],rtol=2e-4,atol=2e-5)
        assert np.array_equal(np.argsort(a["scores"]),np.argsort(b["scores"]))
    return dict(local=digest(local), native=digest(remote), max_absolute_difference=deltas)


def freeze():
    cfg = json.loads((HERE / "input_freeze.json").read_bytes())
    assert cfg["protocol"] == digest(HERE / "PROTOCOL.md")
    runs = {}
    for panel,stamp in cfg["panels"].items():
        source = HERE / f"{panel}_inputs.json"
        scores = HERE / f"{panel}_dense_scores.json"
        assert digest(source) == stamp["inputs_sha"]
        rows = json.loads(scores.read_bytes())
        inp = json.loads(source.read_bytes())
        assert set(rows) == set(inp)
        assert all(set(rows[k]) == set(v["candidates"]) for k,v in inp.items())
        runs[panel] = digest(scores)
    info = dict(inputs=digest(HERE / "input_freeze.json"), sources=digest(HERE / "upstream.json"),
                worker=digest(HERE / "worker.py"), parity=parity(), scores=runs)
    (HERE / "prediction_freeze.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


def votes(table, isdb, column):
    values = pd.Series({k:v[column] for k,v in table.items()}).round(6)
    ranks = values.rank(ascending=False,method="max").astype(int).to_dict()
    lead = [k for k,r in ranks.items() if r == 1 and isdb.get(k) == 1]
    return (lead[0] if lead else None), ranks


def apply(guesses, head, ranks, isdb):
    final = list(guesses)
    if head and head != final[0]:
        final = ([head] + [c for c in final if c != head])[:25]
    eligible = sorted((r,k) for k,r in ranks.items() if r <= 3 and isdb.get(k, 99) <= 5 and k not in final)
    if eligible and (len(eligible) == 1 or eligible[0][0] < eligible[1][0]):
        final = final[:24] + [eligible[0][1]]
    return final


def score():
    frozen = json.loads((HERE / "prediction_freeze.json").read_bytes())
    for panel,(replay,source) in PANELS.items():
        path = HERE / f"{panel}_dense_scores.json"
        assert digest(path) == frozen["scores"][panel]
        raw = json.loads(path.read_bytes())
        inputs = json.loads((HERE / f"{panel}_inputs.json").read_bytes())
        gold = pd.read_json(source / "labels.json").set_index("molecule_id")
        official = json.loads((ROOT / "exp23" / f"{panel}_official.json").read_bytes())["policies"]
        baselines = {"base":replay / "replay_ranked.csv",
                     "ice_tail":ROOT / "exp19/competition_candidate/parity" / f"{panel}_head_tail.csv"}
        observations, result = [], {}
        for name,base in baselines.items():
            assert digest(base) == official[name]["lists_sha256"]
            ranked = pd.read_csv(base,dtype=str,keep_default_na=False).set_index("molecule_id").smiles
            assert ranked.index.is_unique and set(ranked.index) == set(gold.index)
            for mid,s in ranked.items():
                candidates = [key(v.strip()) for v in s.split(";")]
                truth = gold.at[mid,"truth_metric_key"]
                for col,arm in enumerate(("spectra","formula_only")):
                    extra = {}; head = None; ranks = {}
                    if mid in raw:
                        extra = inputs[mid]["isdb"]
                        head,ranks = votes(raw[mid],extra,col)
                    final = apply(candidates,head,ranks,extra)
                    observations.append(dict(molecule_id=mid,name=gold.at[mid,"name"],reference=name,arm=arm,
                                eligible=int(mid in raw), covered=truth in ranks, direct=ranks.get(truth,0),
                                original_rank=rank(candidates,truth), final_rank=rank(final,truth), insertions=int(final != candidates)))
        frame = pd.DataFrame(observations)
        for (name,arm),g in frame.groupby(["reference","arm"]):
            stats = summarize(g)
            assert stats["original_hits"] == official[name]["official_hits"] and abs(stats["original_mrr"]-official[name]["mrr"]) < 1e-12
            stats.update(eligible=int(g.eligible.sum()), covered=int(g.covered.sum()), direct_top1=int(g.direct.eq(1).sum()),
                         direct_mrr=float((1 / g.direct.where(g.direct.between(1,25),np.inf)).mean()),
                         direct_top25=int(g.direct.between(1,25).sum()), firsts=int(g.final_rank.eq(1).sum()),
                         rescued_names=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist(),
                         lost_names=g[g.original_rank.gt(0)&g.final_rank.eq(0)].name.tolist())
            result.setdefault(name,{})[arm] = stats
        frame.to_csv(HERE/f"{panel}_pairs.csv", index=False)
        (HERE/f"{panel}_result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(panel, {k:(v["spectra"]["delta_mrr"],v["formula_only"]["delta_mrr"],v["spectra"]["rescued"]) for k,v in result.items()},flush=True)


if __name__ == "__main__":
    freeze()
    score()

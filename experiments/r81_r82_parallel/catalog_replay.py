"""Replay the frozen rank-two rule on a development popularity list using sealed spectral scores."""
import json

import numpy as np
import pandas as pd

from compare import ci, rank, reciprocal
from curate import CACHE, HERE, R80_CACHE, save_json, sha
from protected import decision, exact_mass, frozen, put_second


def run():
    frozen()
    source = CACHE / "catalog_blind.json"
    locked = CACHE / "r84_catalog.json"
    assert sha(source) == json.loads((HERE / "catalog_results.json").read_bytes())["predictions_sha"]
    assert sha(locked) == json.loads((HERE / "r84_catalog_lock.json").read_bytes())["sha256"]
    catalog = json.loads(source.read_bytes())["by_query"]
    nominations = json.loads(locked.read_bytes())["by_query"]
    sealed = {}
    for q, record in catalog.items():
        original = record["catalogue"][:25]
        entry = nominations.get(q)
        row = dict(original=original, genuine=original, swapped=original)
        if entry is not None and original:
            assert entry["keys"] == record["catalogue"]
            m = exact_mass(entry["structures"][0])
            if np.isfinite(m) and abs(m - entry["neutral"]) <= max(.003, 15.e-6 * entry["neutral"]):
                for label in ("genuine", "swapped"):
                    scores = np.asarray(entry[label])
                    i = decision(scores[:25], scores, entry["keys"], set(original))
                    if i is not None:
                        row[label] = put_second(original, entry["keys"][i])
        sealed[q] = row
    path = CACHE / "r84_catalog_development_actions.json"
    save_json(path, sealed)
    truth = pd.read_csv(R80_CACHE / "evaluation_only.csv").set_index("query").loc[list(sealed)]
    assert len(truth) == 301
    for arm in ("original", "genuine", "swapped"):
        truth[arm] = [rank(sealed[q][arm], k) for q, k in truth.key.items()]
        truth["changed_" + arm] = [sealed[q][arm] != sealed[q]["original"] for q in truth.index]
    def stats(f):
        base = reciprocal(f.original)
        g = dict(n=len(f), reference=float(base.mean()), top1=int((base == 1).sum()))
        for label in ("genuine", "swapped"):
            r = reciprocal(f[label])
            assert np.array_equal(r == 1, base == 1)
            d = r - base
            g[label] = dict(mrr25=float(r.mean()), delta=float(d.mean()), ci97_5=ci(d, f.scaffold), changes=int(f["changed_" + label].sum()),
                            entered25=int(((r > 0) & (base == 0)).sum()), dropped25=int(((r == 0) & (base > 0)).sum()),
                            improved=int((d > 0).sum()), worsened=int((d < 0).sum()))
        return g
    result = dict(all=stats(truth), by_source={s: stats(g) for s, g in truth.groupby("source")}, sealed=sha(path),
                  on_v589=False, on_leaderboard=False, reuse_of_development=True)
    save_json(HERE / "r84_catalog_development.json", result)
    print(json.dumps(result["all"]), flush=True)


if __name__ == "__main__":
    run()

"""Check blind eligibility, negative controls, conditional scoring and frozen training manifests."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from compare import ci, load_catalog, matched_donors, other_candidates, promoted, proposed, views_for
from controls_compare import endpoints
from curate import CACHE, HERE, R80_CACHE, save_json, sha
from features import ADDUCTS, SIGNS, condition_pair, log_probabilities


def check():
    build = json.loads((HERE / "build.json").read_bytes())
    assert all(sha(CACHE / arm / "kernel.py") == v["kernel"] for arm, v in build.items())
    for arm, spec in build.items():
        meta = json.loads((CACHE / arm / "kernel-metadata.json").read_bytes())
        assert meta["enable_gpu"] and meta["is_private"] and not meta["enable_internet"] and meta["kernel_sources"] == []
        assert sha(CACHE / (arm + ".npz")) == spec["plan"] and sha(HERE / "features.py") == spec["features"]
    plan = np.load(CACHE / "r81.npz", allow_pickle=False)
    fit_labels = plan["label"][~plan["validation"].astype(bool)]
    supported = (((fit_labels[:, None] >> np.arange(len(ADDUCTS))) & 1).sum(axis=0) >= 50)
    plan.close()
    probs = np.exp(log_probabilities(np.arange(3 * len(ADDUCTS)).reshape(3, -1) / 3, supported))
    for sign in SIGNS:
        np.testing.assert_allclose(probs[:, sign].sum(axis=1), 1., atol=1e-5)
    assert (probs[:, ~supported] == 0).all()
    q = pq.read_table(R80_CACHE / "queries.parquet")
    assert "normalized_smiles" not in q.schema.names
    source = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["source", "query"]).set_index("query").source.to_dict()
    rows = defaultdict(list)
    for obs in q.to_pylist():
        rows[obs["molecule_id"]].append(obs)
    numbers = {}
    for arm in ("r81", "r82"):
        obs = views_for(arm, q, supported)
        donors = matched_donors(obs, source)
        assert all(source[i] == source[d] and i != d for i, d in donors.items())
        assert len(set(donors.values())) == len(donors)
        numbers[arm] = dict(usable=len(obs), matched=len(donors))
        if arm == "r82":
            for query, (_, delta) in obs.items():
                low, high = endpoints(rows[query])
                np.testing.assert_allclose(high - low, delta, atol=1e-7)
    assert (numbers["r81"]["usable"], numbers["r82"]["usable"]) == (142, 320)
    assert condition_pair([]) is None
    original = ["C", "O", "F", "N"]
    assert promoted(original, [0, 3], np.array([.1, .22 + 1e-5]), .12) == ["N", "C", "O", "F"]
    assert promoted(original, [0, 3], np.array([.1, .21]), .12) == original
    assert proposed(original, ["Cl", "Br"], np.array([.4, .34]), [.24]) == ["C", "O", "Cl", "F", "N"]
    assert proposed(original, ["Cl", "Br"], np.array([.4, .38]), [.24]) == original
    assert ci(np.zeros(3), np.array([2, 2, 4])) == [0., 0.]
    catalog, blocked = load_catalog()
    sample = other_candidates(["Oc1ccccc1O"], 111.04405, catalog, blocked)
    assert len(sample) > 0 and "Oc1ccccc1O" not in sample
    print(json.dumps(numbers), flush=True)
    return numbers


if __name__ == "__main__":
    counts = check()
    save_json(HERE / "checks.json", counts)

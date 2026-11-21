"""Compare two fixed-energy predictors and their average on the locked R82 intervention set."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from compare import compared_indices, ci, identity, predict_structures, promoted, rank, reciprocal
from curate import CACHE, HERE, R80, R80_CACHE, save_json, sha
from features import center_angular_score, condition_pair, spectrum_vector


def endpoints(rows):
    pair = condition_pair(rows)
    if pair is None:
        return None
    selected = {}
    for r in sorted(rows, key=lambda obs: (-len(obs["ms2_mzs"]), str(obs["spectrum_id"]))):
        ev = r["collision_energy_ev"]
        if (r["adduct"] == "[M+H]+" and r["ionization_mode"] == "positive" and r["instrument_type"] == "timsTOF" and
                r["collision_energy_orig_units"] == "eV" and ev is not None and len(ev) == 1 and ev[0] in (40., 60.) and ev[0] not in selected):
            vector = spectrum_vector(r["precursor_mz"], r["ms2_mzs"], r["ms2_normalized_intensities"])
            if vector is not None:
                selected[ev[0]] = vector
    assert sorted(selected) == [40., 60.]
    np.testing.assert_allclose(selected[60.] - selected[40.], pair[1], atol=1.e-7)
    return [selected[40.], selected[60.]]


def compare_controls(base_path, folder):
    frozen = json.loads((HERE / "comparison_freeze.json").read_bytes())
    assert sha(HERE / "controls_compare.py") == frozen["control_comparator"] and sha(HERE / "compare.py") == frozen["comparator"]
    model = folder / "r83_model.npz"
    receipt = json.loads((folder / "r83_receipt.json").read_bytes())
    assert receipt["model_sha"] == sha(model) and sha(HERE / "R83.txt") == receipt["protocol"]
    reference = json.loads((HERE / "r82_results.json").read_bytes())
    action_file = CACHE / "r82_blind_actions.json"
    assert sha(action_file) == reference["actions_sha"]
    action = json.loads(action_file.read_bytes())
    assert action["baseline"] == sha(base_path)
    base = {q: [s.strip() for s in string.split(";") if s.strip()]
            for q, string in pd.read_csv(base_path, dtype=str).set_index("molecule_id").smiles.items()}
    panel = json.loads((R80 / "panel.json").read_bytes())
    assert sha(R80_CACHE / "queries.parquet") == panel["queries"] and len(base) == 500
    raw = defaultdict(list)
    for obs in pq.read_table(R80_CACHE / "queries.parquet").to_pylist():
        raw[obs["molecule_id"]].append(obs)
    heads = {q: base[q][:5] for q, a in action["actions"].items() if a["can_reorder"]}
    names = ["low", "high", "average"]
    outputs = {q: {} for q in base}
    with np.load(model, allow_pickle=False) as weights, threadpool_limits(limits=2):
        scorers, means = [], []
        for name in names[:2]:
            extracted = {k[len(name) + 1:]: weights[k] for k in weights.files if k.startswith(name + "_")}
            scorers.append(predict_structures("r82", extracted, heads))
            means.append(extracted["mean"])
        for q, head in heads.items():
            matched = endpoints(raw[q])
            assert matched is not None
            ranks = compared_indices(head, scorers[0], 5)
            assert len(ranks) >= 2
            values = [center_angular_score(np.stack([p[head[j]] for j in ranks]), x, mu)
                      for p, x, mu in zip(scorers, matched, means)]
            values.append(np.mean(values, axis=0))
            for name, v in zip(names, values):
                ranked = promoted(base[q], ranks, v, .12)
                if ranked != base[q]:
                    outputs[q][name] = ranked
    sealed = CACHE / "r83_blind_controls.json"
    save_json(sealed, dict(baseline=sha(base_path), model=sha(model), controls=outputs, comparator=frozen["control_comparator"]))
    assert sha(R80_CACHE / "evaluation_only.csv") == panel["truth"]
    truth = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["query", "key"]).set_index("query").key
    frame = pd.read_csv(HERE / "r82_by_query.csv").set_index("query")
    assert len(frame) == 500 and frame.reserve.sum() == 199
    for name in names:
        ranks, changes = [], []
        for q, orig in frame.baseline.items():
            out = outputs[q].get(name)
            ranks.append(rank(list(map(identity, out)), truth[q]) if out is not None else orig)
            changes.append(out is not None)
        frame[name], frame["changed_" + name] = ranks, changes
    def summary(f):
        ans = dict(n=len(f), differential_mrr25=float(reciprocal(f.genuine).mean()))
        for name in names:
            rr = reciprocal(f[name])
            d = reciprocal(f.genuine) - rr
            ans[name] = dict(mrr25=float(rr.mean()), delta_vs_v589=float((rr - reciprocal(f.baseline)).mean()),
                             changes=int(f["changed_" + name].sum()), differential_minus_control=float(d.mean()), ci97_5=ci(d, f.scaffold),
                             gained_top1=int((f[name].eq(1) & f.baseline.ne(1)).sum()), lost_top1=int((f[name].ne(1) & f.baseline.eq(1)).sum()))
        return ans
    result = dict(all=summary(frame), reserve=summary(frame[frame.reserve]), by_source={s: summary(g) for s, g in frame.groupby("source")},
                  actions_sha=sha(sealed), internal=receipt["internal_isomers"], public_leaderboard_measured=False)
    result["differential_superior"] = all(result["reserve"][n]["ci97_5"][0] > 0 for n in names)
    save_json(HERE / "r83_results.json", result)
    frame[names + ["genuine", "baseline", "reserve", "scaffold"]].to_csv(HERE / "r83_by_query.csv")
    return result

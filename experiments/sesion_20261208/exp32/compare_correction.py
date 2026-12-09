"""Freeze and compare the corrected FLARE scores with the archived first run."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from evaluate import HERE, ROOT, PANELS, apply, digest, key, rank, summarize, votes


RUN = HERE / "corrected"
MODES = ("primary", "stereo", "tautomer")


def freeze():
    paths = {}
    inputs = json.loads((RUN / "input_freeze.json").read_bytes())
    assert inputs["protocol"] == digest(HERE / "PROTOCOL.md")
    assert inputs["correction_protocol"] == digest(HERE / "CORRECCION.md")
    assert inputs["source"] == digest(HERE / "prepare.py")
    assert inputs["release"] == digest(HERE / "upstream.json")
    for panel, stamp in inputs["panels"].items():
        path = RUN / f"{panel}_inputs.json"
        assert digest(path) == stamp["inputs_sha"]
        queries = json.loads(path.read_bytes())
        for mode in MODES:
            suffix = "" if mode == "primary" else f"_{mode}"
            scores = RUN / f"{panel}_dense_scores{suffix}.json"
            rows = json.loads(scores.read_bytes())
            assert rows.keys() == queries.keys()
            assert all(row.keys() == queries[mid]["candidates"].keys() for mid, row in rows.items())
            paths[scores.name] = digest(scores)
    receipt = dict(input_freeze=digest(RUN / "input_freeze.json"), worker=digest(HERE / "worker.py"),
                   evaluator=digest(Path(__file__)), previous=digest(HERE / "prediction_freeze.json"), scores=paths)
    (RUN / "prediction_freeze.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def ranked_scores(scores, column):
    values = pd.Series({key: scores[key][column] for key in scores}).round(6)
    return values.rank(ascending=False, method="max").astype(int).to_dict()


def report(receipt):
    previous = json.loads((HERE / "prediction_freeze.json").read_bytes())
    results = {}
    db_path = ROOT / "exp01/results/metric_keys.sqlite"
    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
        @lru_cache(None)
        def official(smiles):
            row = db.execute("SELECT k FROM metric WHERE s=?", (smiles,)).fetchone()
            return row[0] if row is not None else key(smiles)

        for panel, (base_dir, source_dir) in PANELS.items():
            labels = pd.read_json(source_dir / "labels.json").set_index("molecule_id")
            baseline_files = {"base": base_dir / "replay_ranked.csv",
                              "ice_tail": ROOT / "exp19/competition_candidate/parity" / f"{panel}_head_tail.csv"}
            reference = json.loads((ROOT / "exp23" / f"{panel}_official.json").read_bytes())["policies"]
            baselines = {}
            for baseline, path in baseline_files.items():
                assert digest(path) == reference[baseline]["lists_sha256"]
                input_rows = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles
                assert input_rows.index.is_unique and set(input_rows.index) == set(labels.index)
                baselines[baseline] = {mid: [official(smiles.strip()) for smiles in row.split(";")]
                                      for mid, row in input_rows.items()}
            before = HERE / f"{panel}_dense_scores.json"
            assert digest(before) == previous["scores"][panel]
            old_inputs = json.loads((HERE / f"{panel}_inputs.json").read_bytes())
            inputs = json.loads((RUN / f"{panel}_inputs.json").read_bytes())
            scores = {"archived": json.loads(before.read_bytes())}
            for mode in MODES:
                suffix = "" if mode == "primary" else f"_{mode}"
                path = RUN / f"{panel}_dense_scores{suffix}.json"
                assert digest(path) == receipt["scores"][path.name]
                scores[mode] = json.loads(path.read_bytes())

            panel_counts, observations = {}, []
            decision_lists = {}
            for mode, row_scores in scores.items():
                source = old_inputs if mode == "archived" else inputs
                preceding = {"primary": "archived", "stereo": "primary", "tautomer": "stereo"}.get(mode)
                for signal, column in (("spectra", 0), ("formula_only", 1)):
                    counts = Counter()
                    direct_scores = []
                    for mid, label in labels.iterrows():
                        truth = label.truth_metric_key
                        table = row_scores.get(mid, {})
                        isdb = source.get(mid, {}).get("isdb", {})
                        head, ranks = votes(table, isdb, column) if table else (None, {})
                        target_rank = ranks.get(truth, 0)
                        counts.update(covered=bool(target_rank), direct_top1=target_rank == 1,
                                      direct_top25=0 < target_rank <= 25)
                        direct_scores.append(1 / target_rank if 0 < target_rank <= 25 else 0.0)
                        if preceding and table and mid in scores[preceding]:
                            earlier = ranked_scores(scores[preceding][mid], column)
                            count_old = {k for k, v in earlier.items() if v == 1}
                            count_new = {k for k, v in ranks.items() if v == 1}
                            counts.update(direct_leader_changed=count_old != count_new,
                                          direct_truth_rank_changed=target_rank != earlier.get(truth, 0))
                        for name, old in baselines.items():
                            starting = old[mid]
                            ranked = apply(starting, head, ranks, isdb)
                            decision_lists[mode, signal, name, mid] = ranked
                            if preceding:
                                counts[f"{name}_lists_changed_vs_previous"] += (
                                    ranked != decision_lists[preceding, signal, name, mid])
                            observations.append(dict(mode=mode, signal=signal, baseline=name, molecule_id=mid,
                                                     name=label["name"], direct_rank=target_rank,
                                                     original_rank=rank(starting, truth), final_rank=rank(ranked, truth),
                                                     insertions=int(ranked != starting)))
                    panel_counts[f"{mode}/{signal}"] = dict(counts, direct_mrr=float(np.mean(direct_scores)))

            frame = pd.DataFrame(observations)
            frame.to_csv(RUN / f"{panel}_paired.csv", index=False)
            shared = inputs.keys() & old_inputs.keys()
            changed_views = {mid for mid in shared if old_inputs[mid]["views"] != inputs[mid]["views"]}
            per_query_difference = {}
            for mid in shared:
                new, old = scores["primary"][mid], scores["archived"][mid]
                deltas = (abs(a - b) for k in new.keys() & old.keys()
                          for a, b in zip(new[k], old[k], strict=True))
                per_query_difference[mid] = max(deltas, default=0.)
            panel_counts["numerical_parity"] = {
                "changed_view_queries": sorted(changed_views),
                "max_abs_score_difference_changed_views": max((per_query_difference[mid] for mid in changed_views), default=0.),
                "max_abs_score_difference_unchanged_views": max((per_query_difference[mid] for mid in shared - changed_views), default=0.),
            }
            panel_counts["policy"] = {}
            for (mode, signal, baseline), group in frame.groupby(["mode", "signal", "baseline"]):
                score = summarize(group)
                assert abs(score["original_mrr"] - reference[baseline]["mrr"]) < 1e-12
                panel_counts["policy"][f"{mode}/{signal}/{baseline}"] = score
            results[panel] = panel_counts
            print(panel, {k: v for k, v in panel_counts.items() if k.endswith("/spectra")}, flush=True)
    (RUN / "comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report(freeze())

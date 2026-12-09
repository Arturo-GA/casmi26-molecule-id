"""Isolate rank-one effects without inserting candidates or altering native coverage."""
import json

import numpy as np
import pandas as pd

from ensemble import HERE, ROOT, PANELS, FAMILIES, load_queries, policy, rank, summarize


def rerank(native, proposed):
    if not native or not proposed or proposed[0] == native[0]:
        return native.copy()
    pos = native.index(proposed[0])
    assert 0 < pos < 5
    return [native[pos], *native[:pos], *native[pos + 1:]]


def run():
    report = {}
    changes = []
    features = ["native", *FAMILIES]
    arms = {"all": features, "portable": ["native", "forward", "dreams"], "permuted": features}
    for limit, folder in [(10, HERE), (25, HERE / "wide")]:
        for panel, queries in load_queries(folder).items():
            names = pd.read_json(ROOT / PANELS[panel][0] / "labels.json").set_index("molecule_id").name
            for arm, columns in arms.items():
                indices = [features.index(x) for x in columns]
                weights = np.array([1.0] + [0.7] * (len(indices) - 1))
                rows = []
                for q in queries:
                    x = q.null if arm == "permuted" else q.features
                    proposed = policy(q, x[:, indices] @ weights)
                    updated = rerank(q.native, proposed)
                    assert sorted(q.native) == sorted(updated) and len(q.native) == len(updated)
                    a, b = rank(q.native, q.truth), rank(updated, q.truth)
                    row = dict(mid=q.mid, scaffold=q.scaffold, original_rank=a, final_rank=b,
                               insertions=int(updated != q.native))
                    rows.append(row)
                    if updated != q.native:
                        changes.append(dict(**row, panel=panel, limit=limit, arm=arm, name=names[q.mid],
                                            original_leader=q.native[0], new_leader=updated[0]))
                frame = pd.DataFrame(rows)
                metrics = summarize(frame)
                d = 1/frame.final_rank.where(frame.final_rank.gt(0), np.inf) - 1/frame.original_rank.where(frame.original_rank.gt(0), np.inf)
                blocks = pd.DataFrame({"group": frame.scaffold, "d": d}).groupby("group").d.agg(["sum","size"]).to_numpy()
                draw = np.random.default_rng(49049).integers(len(blocks), size=(5000, len(blocks)))
                totals = blocks[draw].sum(axis=1)
                metrics["scaffold_ci95"] = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975]).tolist()
                metrics["heads_gained"] = int((frame.final_rank.eq(1) & frame.original_rank.ne(1)).sum())
                metrics["heads_lost"] = int((frame.final_rank.ne(1) & frame.original_rank.eq(1)).sum())
                assert metrics["rescued"] == metrics["lost"] == 0
                report.setdefault(str(limit), {}).setdefault(panel, {})[arm] = metrics
    pd.DataFrame(changes).to_csv(HERE / "head_changes.csv", index=False)
    (HERE / "head_results.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()

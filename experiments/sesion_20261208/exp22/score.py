"""Measure energy pooling on the full denominator of spectrally eligible molecules."""
import json

import numpy as np
import pandas as pd

from compare import HERE, ROOT, digest


def main():
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    assert freeze["protocol_sha256"] == digest(HERE / "PROTOCOL.md")
    report = {}
    for panel in ("rypar_same_method", "enveda"):
        source = ROOT / "exp13" / panel
        path = HERE / f"{panel}_blind.parquet"
        assert digest(path) == freeze[panel]["prediction_sha256"]
        blind = source / "blind.parquet"
        labels = source / "labels.csv"
        manifest = json.loads((source / "manifest.json").read_bytes())
        assert digest(labels) == manifest["labels_sha256"] and digest(blind) == freeze[panel]["query_sha256"]
        ids = pd.read_parquet(blind, columns=["molecule_id"]).molecule_id.unique()
        gold = pd.read_csv(labels).set_index("molecule_id").truth_metric_key.reindex(ids)
        assert gold.notna().all() and gold.is_unique
        data = pd.read_parquet(path)
        data["correct"] = data.key.eq(data.molecule_id.map(gold))
        paired = gold.to_frame()
        results = {}
        for arm, rows in data.groupby("arm"):
            hits = rows[rows.correct].set_index("molecule_id").r
            r = hits.reindex(ids).fillna(0)
            rr = 1 / r.where(r.between(1, 25), np.inf)
            paired[arm] = r
            paired[arm + "_rr"] = rr
            agreement = rows[rows.r.eq(1) & rows.key.eq(rows.isdb_key)]
            results[arm] = {"queries": len(ids), "formula_window_contains_truth": len(hits),
                            "top1": int(r.eq(1).sum()), "top25": int(r.between(1, 25).sum()),
                            "mrr25": float(rr.mean()), "agreements": len(agreement),
                            "correct_agreements": int(agreement.correct.sum())}
        delta = paired.pool_rr - paired.mean_rr
        rng = np.random.default_rng(2608)
        ci = np.quantile(rng.choice(delta.to_numpy(), (10000, len(delta))).mean(axis=1), [0.025, 0.975])
        results["pool_vs_mean"] = {"delta_mrr": float(delta.mean()), "ci95": ci.tolist(),
                                   "top1_gained": int((paired.pool.eq(1) & ~paired["mean"].eq(1)).sum()),
                                   "top1_lost": int((~paired.pool.eq(1) & paired["mean"].eq(1)).sum())}
        paired.to_csv(HERE / f"{panel}_paired.csv")
        report[panel] = results
    (HERE / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()

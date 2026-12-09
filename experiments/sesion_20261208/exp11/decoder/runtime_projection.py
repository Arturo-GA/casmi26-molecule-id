"""Measure stored local pilot times and calculate explicit T4 planning scenarios."""

import json
from pathlib import Path

from common import HERE, digest

import numpy as np


def main():
    folder = HERE / "msg-aug"
    freeze = json.loads((folder / "pilot_freeze.json").read_bytes())
    actual = {}
    for arm in ("real", "control"):
        path = folder / f"pilot_{arm}_predictions.jsonl"
        assert digest(path) == freeze["arms"][arm]["predictions_sha256"]
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        seconds = np.array([row["seconds"] for row in rows])
        samples = sum(row["attempted"] for row in rows)
        median, p90 = np.quantile(seconds, [0.5, 0.9])
        actual[arm] = dict(queries=len(rows), samples=samples, total_seconds=float(seconds.sum()),
                           mean_query_seconds=float(seconds.mean()), median_query_seconds=float(median),
                           p90_query_seconds=float(p90), first_query_seconds=float(seconds[0]),
                           samples_per_second=samples / float(seconds.sum()),
                           mean_target_length=float(np.mean([v for row in rows for v in row["target_lengths"]])))
    per_query = np.mean([arm["mean_query_seconds"] for arm in actual.values()])
    planning = {}
    for n in (36, 100, 200, 400):
        planning[n] = {f"{slower}x": n * per_query * slower / 3600 for slower in (1, 2, 3, 5)}
    capacity = {}
    for base_h in (2, 4, 6, 8):
        capacity[base_h] = {f"{slower}x": int((9 - base_h - 0.25) * 3600 / (per_query * slower))
                            for slower in (2, 3, 5)}
    result = dict(measurement="local RTX 5070 Ti, FP32, 128 draws, batch 16, formula conditioned",
                  mean_local_query_seconds=float(per_query), actual=actual,
                  decoder_only_hours_by_eligible_queries_and_slowdown=planning,
                  approximate_query_capacity_by_base_hours_and_slowdown=capacity,
                  notebook_cap_hours=9, illustrative_reserve_hours=0.25,
                  t4_measured=False)
    output = json.dumps(result, indent=2) + "\n"
    (HERE / "runtime_projection.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()

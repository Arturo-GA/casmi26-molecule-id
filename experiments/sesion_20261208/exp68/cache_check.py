"""Measure preselected cache coverage and the retained changes after the atlas lists are sealed."""

from pathlib import Path
import json
from statistics import mean

import pandas as pd

from cache_policy import select
from fetch import HERE, ROOT


def main():
    frame = pd.read_parquet(HERE / "cache_universe.parquet")
    cohorts = [json.loads((ROOT / d / "cohort.json").read_bytes()) for d in ("exp61", "exp62")]
    cohorts = {n: {mid: row["formula"] for p in groups.values() for mid, row in p.items()}
               for n, groups in zip(("discovery", "confirmation"), cohorts)}
    actual = json.loads((HERE / "results.json").read_bytes())["rows"]
    def rr(rank):
        return 1 / rank if rank else 0.0
    out = {}
    for budget in (50000, 250000, 1000000, 5000000):
        out[budget] = {}
        for policy in ("density", "frequency"):
            formulas, cost = select(frame, policy, budget)
            kept = {}
            for arm in ("real_ice", "real_glacier", "real_consensus", "donor_consensus"):
                arm_ranks = [row[arm] if cohorts["confirmation"][row["mid"]] in formulas else row["base"] for row in actual]
                kept[arm] = dict(rescued=sum(r > 0 and row["base"] == 0 for r, row in zip(arm_ranks, actual)),
                                 losses=sum(r == 0 and row["base"] > 0 for r, row in zip(arm_ranks, actual)),
                                 delta_mrr=mean(rr(r) - rr(row["base"]) for r, row in zip(arm_ranks, actual)))
            out[budget][policy] = dict(estimated_mass_rows=cost, formula_count=len(formulas), covered={
                n: sum(f in formulas for f in mids.values()) for n,mids in cohorts.items()}, retained=kept)
    (HERE / "cache_sensitivity.json").write_text(json.dumps(dict(source_formulas=len(frame), checked=out), indent=2), encoding="utf8")
    for b, items in out.items():
        print(b, {p: (d["covered"], d["retained"]["real_consensus"]) for p, d in items.items()}, flush=True)


if __name__ == "__main__":
    main()

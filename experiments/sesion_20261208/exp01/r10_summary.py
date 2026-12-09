"""Summarize paired performance on the frozen R10 splits and reference census."""
import json
from pathlib import Path

import pandas as pd

from compare_windows import paired
from evaluate import OUT, summary


def main():
    root = Path(__file__).resolve().parents[1]
    census = pd.read_csv(root / "baseline/r10_cohort_fast/reference_census.csv")
    ranks = pd.read_parquet(OUT / "r10_midx0479_comparison.parquet")
    scores = pd.read_parquet(OUT / "r10_ranks.parquet")
    assert len(census) == 512 and census.query_raw_key.is_unique
    result = {}
    for label, mask in {
        "all": census.query_raw_key.notna(), "calibration": census.historical_split.eq("calibration"),
        "confirmation": census.historical_split.eq("confirmation"),
        "no_reference": ~census.reference_membership,
        "confirmation_no_reference": census.historical_split.eq("confirmation") & ~census.reference_membership,
        "frozen96": census.selected,
    }.items():
        keys = census.loc[mask, "query_raw_key"]
        subset = ranks.loc[ranks.query_raw_key.isin(keys)]
        base = subset.loc[subset.arm == "base"]
        assert len(base) == len(keys)
        item = {"base":summary(base)}
        for arm in ("agree_at_1","lotus_at_2","ice_at_2"):
            modified = subset.loc[subset.arm == arm]
            item[arm] = {**summary(modified), "against_base":paired(modified,base)}
        base_ranks = base.set_index("query_raw_key")["rank"]
        missed = set(base_ranks.index[base_ranks == 0])
        source_keys = set()
        source_top25 = set()
        for source in ("lotus","ice"):
            rows = scores.loc[scores.query_raw_key.isin(keys) & scores.arm.eq(source)]
            hit_keys = rows.loc[rows["rank"] == 1, "query_raw_key"]
            original = base_ranks.reindex(hit_keys)
            source_keys.update(rows.loc[rows.covered,"query_raw_key"])
            source_top25.update(rows.loc[rows["rank"].between(1,25),"query_raw_key"])
            item[source] = {**summary(rows), "original_ranks_for_direct_top1":
                {int(rank):int(n) for rank,n in original.value_counts().items()}}
        item["missed_by_baseline"] = len(missed)
        item["missed_covered_by_either_source"] = len(missed & source_keys)
        item["missed_in_either_source_top25"] = len(missed & source_top25)
        result[label] = item
    (OUT / "r10_by_split.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

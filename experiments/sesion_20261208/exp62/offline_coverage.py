"""Evaluate a formula cache selected solely by an independent natural-product catalogue."""
from collections import Counter

import pandas as pd

from challenge import HERE, ROOT, first, save


def run():
    catalog = ROOT / "research_wide/catalogue_inputs/natural_products.parquet"
    frame = pd.read_parquet(catalog, columns=["formula","scorer_key","in_lotus","in_npatlas"])
    public = frame.dropna(subset=["formula","scorer_key"]).drop_duplicates(["formula","scorer_key"])
    public = public[public.formula.str.fullmatch(r"(?:[A-Z][a-z]?[0-9]*)+")]
    counts = Counter(public.formula)
    ordered = sorted(counts, key=lambda f:(-counts[f], f))
    rankings = {f:i for i,f in enumerate(ordered, 1)}
    cohorts = {"pilot":first.read(first.HERE / "cohort.json"), "confirmation":first.read(HERE / "cohort.json")}
    report = dict(input_sha256=first.sha(catalog), public_identities=int(public.scorer_key.nunique()),
                  formulas=len(rankings), policy="Decreasing catalogue connectivity count, ties lexicographic",
                  cutoffs={}, observed_queries={})
    for budget in (100, 500, 2000, 5000, 10000):
        panel_rows = {}
        for cohort, panels in cohorts.items():
            panel_rows[cohort] = {p:sum(rankings.get(v["formula"], len(ordered)+1) <= budget
                                        for v in queries.values()) for p,queries in panels.items()}
        report["cutoffs"][budget] = dict(public_min_identities=counts[ordered[min(budget,len(ordered))-1]],
                                         queries_included=panel_rows)
    for cohort, panels in cohorts.items():
        report["observed_queries"][cohort] = {p:{k:rankings.get(v["formula"]) for k,v in cases.items()}
                                              for p,cases in panels.items()}
    save(HERE / "offline_coverage.json", report)
    print(report["formulas"], report["cutoffs"])


if __name__ == "__main__":
    run()

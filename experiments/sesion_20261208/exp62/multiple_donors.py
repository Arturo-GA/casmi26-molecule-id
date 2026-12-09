"""Sensitivity to donor choice in the 28 prospectively selected MFSA molecules."""
from collections import defaultdict, Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from challenge import HERE, ROOT, first, save
import rank as confirm
import rank_atlas as atlas


def run():
    seal = first.read(HERE / "prediction_freeze.json")
    cases = first.read(HERE / "cohort.json")["mfsa"]
    blind = ROOT / "exp29/blind/casmi_blind_panel.parquet"
    data = pd.read_parquet(blind)
    assert first.sha(blind) == first.read(HERE / "freeze.json")["panels"]["mfsa"]["source"]
    by_window = defaultdict(list)
    for mid, row in cases.items():
        by_window[row["formula"] + "_" + row["sign"]].append((mid, row))
    predictions = {}
    for stem, group in by_window.items():
        meta = confirm.receipt_for(stem)
        receipt = first.read(meta)
        f = meta.parent / receipt["rows"]
        assert first.sha(f) == receipt["files"][receipt["rows"]]
        bank = atlas.profiles(dict(receipt, rows=str(f.resolve())))
        for mid, row in group:
            prior = HERE / "blind" / ("mfsa_" + mid + ".json")
            assert first.sha(prior) == seal["files"][prior.name]
            initial = first.read(prior)
            sign = row["sign"]
            prec = row["neutral_mass"] + (first.PROTON if sign == "pos" else -first.PROTON)
            source = data[data.adduct.eq(first.ADDUCT[sign])]
            distance = (source.groupby("molecule_id").precursor_mz.median() - prec).abs()
            others = sorted((float(v), k) for k,v in distance.items() if k != mid and v > .03)
            assert others[0][1] == row["donor"]
            predictions[mid] = {}
            for delta, who in [(0,mid), *others[:10]]:
                part = source[source.molecule_id.eq(who)]
                table = atlas.scores(bank, part, prec - 1.5)
                ranks = atlas.ranks({k:v[0] for k,v in table.items()})
                added = confirm.tail(table, row["base"], ranks)
                if who in (mid, row["donor"]):
                    channel = "real" if who == mid else "donor"
                    assert ranks == initial[channel]["ranks"] and added == initial[channel]["inserted"]
                predictions[mid][who] = dict(mass_distance=delta, ranks=ranks, added=added)
    sealed = HERE / "mfsa_ten_donor_predictions.json"
    atlas.save(sealed, dict(parent=first.sha(HERE / "prediction_freeze.json"), code=first.sha(Path(__file__)), queries=predictions))
    labels = {v["molecule_id"]:v for v in first.read(ROOT / "exp29/labels.json")}
    rows, probabilities, real = [], [], 0
    for mid, samples in predictions.items():
        target = labels[mid]["truth_metric_key"]
        base = cases[mid]["base"]
        if target in base:
            continue
        actual = samples[mid]
        controls = [v for who,v in samples.items() if who != mid]
        observed = target in actual["added"]
        hits = sum(target in v["added"] for v in controls)
        real += observed
        probabilities.append(hits / len(controls))
        rows.append(dict(name=labels[mid]["name"], observed=observed, real_rank=actual["ranks"].get(target),
                         donors=len(controls), donor_hits=hits, donor_ranks=[v["ranks"].get(target) for v in controls]))
    # Exact convolution under independent, uniform picks from each query's ten matched donor spectra.
    distribution = np.array([1.0])
    for p in probabilities:
        distribution = np.convolve(distribution, [1-p, p])
    stats = dict(n=len(cases), missing=len(rows), actual_rescues=real, donor_expected=sum(probabilities),
                 donor_probability_at_least_real=float(distribution[real:].sum()),
                 donor_distribution=distribution.tolist(), cases=rows, blind=first.sha(sealed))
    save(HERE / "mfsa_ten_donor_results.json", stats)
    print(stats)


if __name__ == "__main__":
    run()

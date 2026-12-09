"""Measure exact top-score ties on frozen agreement proposals without reranking."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE.parent / "results" / "novel"
sys.path.insert(0, str(HERE / "runtime"))
from metric_key import metric_key


def fingerprint(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def tally(panel, root):
    artifacts = {
        "proposals": RESULTS / f"{panel}_all_proposals.parquet",
        "lotus": RESULTS / f"{panel}_lotus_ranked.parquet",
        "ice": RESULTS / f"{panel}_ice_ranked.parquet",
        "queries": root / "blind" / "casmi_blind_panel.parquet",
        "labels": root / "labels.json",
    }
    hashes = {path.name: fingerprint(path) for path in artifacts.values()}
    freeze = RESULTS / f"{panel}_blind_freeze.json"
    if freeze.exists():
        assert all(hashes[name] == digest for name, digest in json.loads(freeze.read_bytes()).items())
    labels = pd.read_json(artifacts["labels"]).set_index("molecule_id").truth_metric_key
    proposals = pd.read_parquet(artifacts["proposals"])
    agrees = proposals.loc[proposals.arm.eq("agreement")].copy()
    assert agrees.molecule_id.is_unique
    winners = {}
    all_ties = {}
    for bank in ("lotus", "ice"):
        ranks = pd.read_parquet(artifacts[bank])
        assert not ranks.duplicated(["molecule_id", "metric_key"]).any()
        positive = ranks[ranks.score.gt(0)]
        leaders = positive[positive.score.eq(positive.groupby("molecule_id").score.transform("max"))]
        winners[bank] = leaders.groupby("molecule_id").metric_key.agg(set).to_dict()
        all_ties[bank] = {mid for mid, keys in winners[bank].items() if len(keys) > 1}
    counts = Counter(queries=len(labels), agreement=len(agrees))
    for bank in winners:
        counts[f"top_ties_{bank}_all"] = len(all_ties[bank])
    counts["top_ties_either_all"] = len(all_ties["lotus"] | all_ties["ice"])
    for row in agrees.itertuples(index=False):
        mid, key = row.molecule_id, metric_key(row.smiles)
        assert key in winners["lotus"][mid] and key in winners["ice"][mid]
        lotus_tie = mid in all_ties["lotus"]
        ice_tie = mid in all_ties["ice"]
        correct = key == labels[mid]
        counts["agreement_exact"] += correct
        counts["agreement_lotus_tie"] += lotus_tie
        counts["agreement_ice_tie"] += ice_tie
        counts["agreement_both_tie"] += lotus_tie and ice_tie
        counts["agreement_either_tie"] += lotus_tie or ice_tie
        counts["agreement_either_tie_exact"] += correct and (lotus_tie or ice_tie)
        counts["agreement_both_unique"] += not (lotus_tie or ice_tie)
        counts["agreement_both_unique_exact"] += correct and not (lotus_tie or ice_tie)
    return dict(counts), hashes


def main():
    panels = {"ciead": ROOT / "exp03/panel/ciead", "rypar": ROOT / "exp03/panel",
              "myco": ROOT / "exp07/myco_panel"}
    total = Counter()
    outputs = {}
    for name, folder in panels.items():
        counts, hashes = tally(name, folder)
        outputs[name] = dict(counts=counts, sha256=hashes)
        total.update(counts)
    print(json.dumps(dict(panels=outputs, total=total), indent=2))


if __name__ == "__main__":
    main()

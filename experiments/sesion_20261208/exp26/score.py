"""Compare diagnostic-fragment rescoring with both controls using the CASMI identity metric."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp23"))
from compare import PANELS, apply, digest, key, rank, summarize


def evaluate(panel, manifest):
    source, replay = (ROOT / p for p in PANELS[panel])
    csv = replay / "replay_ranked.csv"
    if not csv.exists() or not (replay / "replay_audit.json").exists():
        print(panel, "pending replay", flush=True)
        return
    receipt = json.loads((replay / "replay_audit.json").read_bytes())
    assert digest(csv) == receipt["final_sha"] and digest(source / "blind/casmi_blind_panel.parquet") == receipt["query_sha"]
    blind = HERE / f"{panel}_blind.json"
    assert digest(blind) == manifest["panels"][panel]
    guesses = json.loads(blind.read_bytes())
    base = pd.read_csv(csv, keep_default_na=False, dtype=str)
    gold = pd.read_json(source / "labels.json").set_index("molecule_id")
    assert base.molecule_id.is_unique and set(base.molecule_id) == set(guesses) == set(gold.index)
    reference = json.loads((ROOT / "exp23" / f"{panel}_blind.json").read_bytes())
    known = pd.read_parquet(replay / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    lookup = dict(zip(known.smiles, known.metric_key, strict=True))
    rows = []
    for mid, smiles in base.itertuples(index=False):
        original = [lookup[s] if s in lookup else key(s) for s in smiles.split(";") if s]
        assert len(original) <= 25 and None not in original
        pooled = apply(original, guesses[mid]["pooled"], "ice_tail")
        assert pooled == apply(original, reference[mid], "ice_tail") and guesses[mid]["pooled"]["ice"] == reference[mid]["ice"]
        truth = gold.at[mid, "truth_metric_key"]
        for arm, calls in guesses[mid].items():
            final = apply(original, calls, "ice_tail")
            rows.append(dict(molecule_id=mid, name=gold.at[mid, "name"], arm=arm, original_rank=rank(original, truth),
                             final_rank=rank(final, truth), pooled_rank=rank(pooled, truth), insertions=int(final != original),
                             edits_vs_pooled=int(final != pooled)))
    pairs = pd.DataFrame(rows)
    results = {}
    for arm, group in pairs.groupby("arm"):
        stats = {}
        for comparison, ranks, edits in [("base", group.original_rank, group.insertions), ("pooled", group.pooled_rank, group.edits_vs_pooled)]:
            metric = summarize(group.assign(original_rank=ranks, insertions=edits))
            metric["leaders_gained"] = group[ranks.ne(1) & group.final_rank.eq(1)].name.tolist()
            metric["leaders_lost"] = group[ranks.eq(1) & group.final_rank.ne(1)].name.tolist()
            metric["rescued_names"] = group[ranks.eq(0) & group.final_rank.gt(0)].name.tolist()
            stats[comparison] = metric
        results[arm] = stats
    pairs.to_csv(HERE / f"{panel}_pairs.csv", index=False)
    (HERE / f"{panel}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(panel, [(k, v["pooled"]["changed_lists"], round(v["pooled"]["delta_mrr"], 5), v["pooled"]["rescued"], v["pooled"]["lost"]) for k, v in results.items()], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("panels", nargs="*", default=list(PANELS))
    manifest = json.loads((HERE / "freeze.json").read_bytes())
    assert manifest["protocol"] == digest(HERE / "PROTOCOL.md") and manifest["code"] == digest(HERE / "predict.py")
    for p in ap.parse_args().panels:
        evaluate(p, manifest)

"""Score the derivative consensus after all three panels are frozen."""
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp23"))
from compare import PANELS, digest, key, rank, summarize


def score(panel):
    folder, replay = (ROOT / p for p in PANELS[panel])
    gold = pd.read_json(folder / "labels.json").set_index("molecule_id")
    base = replay / "replay_ranked.csv"
    if not (replay / "replay_audit.json").is_file():
        return
    audit = json.loads((replay / "replay_audit.json").read_bytes())
    assert digest(base) == audit["final_sha"] and digest(folder / "blind/casmi_blind_panel.parquet") == audit["query_sha"]
    calls = json.loads((HERE / f"{panel}_blind.json").read_bytes())
    source = pd.read_csv(base, keep_default_na=False, dtype=str)
    scans = pd.read_parquet(folder / "blind/casmi_blind_panel.parquet", columns=["molecule_id", "adduct"])
    assert source.molecule_id.is_unique and set(source.molecule_id) == set(gold.index) == set(scans.molecule_id)
    assert set(calls) == set(scans.loc[scans.adduct.eq("[M+H]+"), "molecule_id"])
    catalogue = pd.read_parquet(replay / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    mapping = dict(zip(catalogue.smiles, catalogue.metric_key))
    rankings = pd.read_parquet(HERE / f"{panel}_ranked.parquet")
    hits = rankings[rankings.key.eq(rankings.molecule_id.map(gold.truth_metric_key))].set_index(["molecule_id", "arm"])["rank"]
    rows = []
    arms = ("complete_real", "complete_donor", "outside_pool_real", "outside_pool_donor")
    for mid, smiles in source.itertuples(index=False):
        original = [mapping[s] if s in mapping else key(s) for s in smiles.split(";") if s]
        assert len(original) <= 25 and None not in original
        truth = gold.at[mid, "truth_metric_key"]
        for arm in arms:
            additions = [k for k in calls.get(mid, {}).get(arm, []) if k not in original]
            final = original[:25-len(additions)] + additions
            rows.append(dict(molecule_id=mid, name=gold.at[mid, "name"], arm=arm, rank_generated=int(hits.get((mid, arm), 0)),
                             original_rank=rank(original, truth), final_rank=rank(final, truth), insertions=len(additions)))
    pairs = pd.DataFrame(rows)
    results = {}
    for arm, part in pairs.groupby("arm"):
        cohort = {}
        for group_name, g in (("all", part), ("excluding_discovery", part[part.name.str.casefold().ne("mimulone g")])):
            stat = summarize(g)
            stat["rescued_names"] = g.loc[g.original_rank.eq(0) & g.final_rank.gt(0), "name"].tolist()
            stat["lost_names"] = g.loc[g.original_rank.gt(0) & g.final_rank.eq(0), "name"].tolist()
            stat["misses_with_generated_identity"] = int((g.original_rank.eq(0) & g.rank_generated.gt(0)).sum())
            cohort[group_name] = stat
        results[arm] = cohort
    pairs.to_csv(HERE / f"{panel}_pairs.csv", index=False)
    (HERE / f"{panel}_result.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(panel, {k: (v["all"]["rescued"], v["all"]["lost"], v["all"]["misses_with_generated_identity"]) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    for p in PANELS:
        frozen = json.loads((HERE / f"{p}_freeze.json").read_bytes())
        assert all(digest(ROOT / name) == h for name, h in frozen.items())
    for p in PANELS:
        score(p)

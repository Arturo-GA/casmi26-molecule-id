"""Evaluate frozen full-window rankings and a single third-position insertion per query."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from rank import HERE, ROOT, PANELS, MODES, digest, identity, leaders

sys.path.insert(0, str(ROOT / "exp03"))
from evaluate_rescues import rank, summarize


def main():
    record = json.loads((HERE / "freeze.json").read_bytes())
    assert record["code"] == digest(HERE / "rank.py") and record["protocol"] == digest(HERE / "PROTOCOL.md")
    for panel, (replay, source) in PANELS.items():
        path = HERE / f"{panel}_blind.parquet"
        assert record["files"][path.name] == digest(path)
        predictions = pd.read_parquet(path)
        gold = pd.read_json(source / "labels.json").set_index("molecule_id")
        paths = {"base": replay / "replay_ranked.csv",
                 "ice_tail": ROOT / "exp19/competition_candidate/parity" / f"{panel}_head_tail.csv"}
        published = json.loads((ROOT / "exp23" / f"{panel}_official.json").read_bytes())["policies"]
        original = {}
        for name, original_file in paths.items():
            assert published[name]["lists_sha256"] == digest(original_file)
            original[name] = pd.read_csv(original_file, dtype=str, keep_default_na=False).set_index("molecule_id").smiles.map(
                lambda value: [identity(s.strip()) for s in value.split(";")])
            assert original[name].index.is_unique and set(original[name].index) == set(gold.index)
        metrics, all_pairs = {}, []
        for arm in MODES:
            scores = predictions[["molecule_id","metric_key",arm]].copy()
            scores["rank"] = scores.groupby("molecule_id")[arm].rank(ascending=False, method="max")
            scores["gold"] = scores.molecule_id.map(gold.truth_metric_key)
            located = scores[scores.metric_key.eq(scores.gold)].set_index("molecule_id")["rank"].reindex(gold.index)
            rr = (1 / located.where(located <= 25, np.inf)).mean()
            cutoff = record["arms"][arm]["cutoff"]
            top = leaders(scores, arm)
            eligible = top[top.gap.ge(cutoff)] if cutoff is not None else top.iloc[:0]
            proposals = eligible.set_index("molecule_id").metric_key.to_dict()
            metrics[arm] = dict(n=len(gold), covered=int(located.notna().sum()), top1=int(located.eq(1).sum()),
                                top25=int(located.le(25).sum()), direct_mrr=float(rr), eligible=len(proposals))
            for name, originals in original.items():
                pairs = []
                for mid, guesses in originals.items():
                    target = proposals.get(mid)
                    changed = target is not None and target not in guesses
                    adjusted = (guesses[:2] + [target] + guesses[2:])[:25] if changed else guesses
                    truth = gold.at[mid, "truth_metric_key"]
                    pairs.append(dict(molecule_id=mid, name=gold.at[mid,"name"], arm=arm, reference=name,
                                      original_rank=rank(guesses, truth), final_rank=rank(adjusted, truth), insertions=int(changed)))
                frame = pd.DataFrame(pairs)
                m = summarize(frame)
                m["rescued_names"] = frame.loc[frame.original_rank.eq(0) & frame.final_rank.gt(0), "name"].tolist()
                m["lost_names"] = frame.loc[frame.original_rank.gt(0) & frame.final_rank.eq(0), "name"].tolist()
                assert m["original_hits"] == published[name]["official_hits"] and abs(m["original_mrr"]-published[name]["mrr"]) < 1e-12
                missed = frame.loc[frame.original_rank.eq(0),"molecule_id"]
                m["standalone_top25_on_misses"] = int(located.reindex(missed).le(25).sum())
                metrics[arm][name] = m
                all_pairs.extend(pairs)
        pd.DataFrame(all_pairs).to_csv(HERE / f"{panel}_pairs.csv", index=False)
        (HERE / f"{panel}_result.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(panel, {a:(m["top1"],m["top25"],m["base"]["rescued"],m["ice_tail"]["delta_mrr"]) for a,m in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()

"""Measure the frozen conditional sequence scores against natural-product panels."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp09"))
from score_promotions import PANELS, key, rank, summarize

ARMS = ("relative", "donor_relative", "absolute", "donor_absolute")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score(panel, predictions):
    source, replay = (ROOT / folder for folder in PANELS[panel])
    gold = pd.read_json(source / "labels.json").set_index("molecule_id")
    assert gold.index.is_unique and gold.truth_metric_key.is_unique
    refs = gold.truth_metric_key
    path = HERE / f"{panel}_scores.parquet"
    assert digest(path) == predictions[path.name]
    frame = pd.read_parquet(path)
    inputs = json.loads((HERE / f"{panel}_inputs.json").read_bytes())
    expected = {(mid, k) for mid, q in inputs.items() if None not in q["candidates"].values() for k in q["candidates"]}
    assert set(zip(frame.molecule_id, frame.metric_key)) == expected and len(frame) == len(expected)
    assert set(frame.molecule_id) <= set(refs.index) and np.isfinite(frame[list(ARMS)]).all().all()
    base_path = replay / "replay_ranked.csv"
    audit_path = replay / "replay_audit.json"
    original = {}
    if base_path.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_bytes())
        assert digest(base_path) == audit["final_sha"] and digest(source / "blind/casmi_blind_panel.parquet") == audit["query_sha"]
        base = pd.read_csv(base_path, dtype=str, keep_default_na=False).set_index("molecule_id")
        assert base.index.is_unique and set(base.index) == set(refs.index)
        catalog = pd.read_parquet(replay / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
        lookup = dict(zip(catalog.smiles, catalog.metric_key, strict=True))
        for mid, smiles in base.smiles.items():
            original[mid] = [lookup[s] if s in lookup else key(s) for s in smiles.split(";") if s]
            assert len(original[mid]) <= 25 and None not in original[mid]
    mist = pd.read_csv(ROOT / "exp11/results/retrieval/msg-aug" / f"{panel}_agreement.csv").set_index("molecule_id").metric_key
    outputs = {}
    details = []
    for arm in ARMS:
        order = frame.groupby("molecule_id")[arm].rank(ascending=False, method="max")
        match = frame.metric_key.eq(frame.molecule_id.map(refs))
        observed = pd.Series(order[match].astype(int).values, index=frame.loc[match, "molecule_id"]).reindex(refs.index).fillna(0).astype(int)
        winners = frame[order.eq(1) & frame.metric_key.eq(frame.isdb)].set_index("molecule_id").metric_key.to_dict()
        stats = dict(queries=len(gold), windows=len(inputs), covered_truths=int(observed.gt(0).sum()),
                     retrieval_top1=int(observed.eq(1).sum()),
                     retrieval_top25=int(observed.between(1, 25).sum()),
                     retrieval_mrr25=float((1 / observed.where(observed.between(1, 25), np.inf)).mean()),
                     proposals=len(winners), shared_mist_agreements=sum(mist.get(mid) == k for mid, k in winners.items()))
        for mid, truth in refs.items():
            r = dict(molecule_id=mid, name=gold.at[mid, "name"], arm=arm, truth_rank_in_window=int(observed[mid]),
                     winner=winners.get(mid), shared_with_mist=mid in winners and winners[mid] == mist.get(mid))
            if original:
                current = original[mid]
                winner = winners.get(mid)
                final = ([winner] + [k for k in current if k != winner])[:25] if winner else current
                r.update(original_rank=rank(current, truth), final_rank=rank(final, truth), insertions=int(final != current))
            details.append(r)
        if original:
            rows = pd.DataFrame(details[-len(gold):])
            paired = summarize(rows)
            paired["leaders_gained"] = rows[rows.original_rank.ne(1) & rows.final_rank.eq(1)].name.tolist()
            paired["leaders_lost"] = rows[rows.original_rank.eq(1) & rows.final_rank.ne(1)].name.tolist()
            paired["rescued_names"] = rows[rows.original_rank.eq(0) & rows.final_rank.gt(0)].name.tolist()
            stats["against_control"] = paired
        outputs[arm] = stats
    pd.DataFrame(details).to_csv(HERE / f"{panel}_paired.csv", index=False)
    (HERE / f"{panel}_result.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(panel, [(a, s["proposals"], s["retrieval_top1"], round(s.get("against_control", {}).get("delta_mrr", 0), 5)) for a, s in outputs.items()], flush=True)


if __name__ == "__main__":
    assert rdBase.rdkitVersion == "2026.03.3"
    inputs = json.loads((HERE / "inputs_frozen.json").read_bytes())
    assert all(digest(HERE / name) == expected for name, expected in inputs.items())
    manifest = json.loads((HERE / "prediction_freeze.json").read_bytes())
    assert digest(HERE / "PROTOCOL.md") == manifest["protocol"] and digest(HERE / "infer.py") == manifest["inference"]
    assert set(manifest["outputs"]) == {f"{p}_scores.parquet" for p in PANELS}
    for p in PANELS:
        score(p, manifest["outputs"])

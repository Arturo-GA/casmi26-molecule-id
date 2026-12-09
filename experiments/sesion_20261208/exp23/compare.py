"""Freeze and score the joint head and full-window tail without refitting thresholds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "exp03"), str(ROOT / "exp01/competition_candidate/runtime")]
from evaluate_rescues import key, rank, summarize
from sim_core import consensus

PANELS = {"rypar": ("exp03/panel", "exp03/base531/results"),
          "ciead": ("exp03/panel/ciead", "exp03/base531/ciead/results"),
          "myco": ("exp07/myco_panel", "exp07/base531/results")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(panel):
    folder = ROOT / "exp19/run/blind" / panel
    stamp = json.loads((folder.parent / "prediction_freeze.json").read_bytes())["panels"][panel]
    for filename, expected in stamp["files"].items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Unexpected fresh simulator output {filename}")
    d = ROOT / "exp11/results/retrieval/msg-aug"
    mist_path = d / f"{panel}_agreement.csv"
    mist_receipt = json.loads((d / f"{panel}_agreement_receipt.json").read_bytes())
    assert digest(mist_path) == mist_receipt[mist_path.name]
    mist = pd.read_csv(mist_path).set_index("molecule_id").metric_key.to_dict()
    ice = {mid: key(s) for mid, s in json.loads((folder / "proposals.json").read_bytes()).items()}
    common = set(ice) & set(mist)
    if any(ice[mid] != mist[mid] for mid in common) or None in ice.values():
        raise ValueError("Contradictory head votes for the same ISDB leader")
    spectra = pd.read_parquet(folder / "isdb_ranked.parquet")
    fresh = pd.read_parquet(folder / "fresh_ranked.parquet")
    decisions = pd.read_json(folder / "query_decisions.json").set_index("molecule_id")
    eligible = decisions.index[(decisions.eligible_rows.gt(0)) & decisions.missing_rows.eq(0)
                               & decisions.failed_candidates.map(len).eq(0)]
    fresh = fresh[fresh.molecule_id.isin(eligible)]
    tail = consensus(spectra, fresh)
    tail["key"] = tail.smiles.map(key)
    assert tail.key.notna().all()
    entries = {}
    for mid in decisions.index:
        proposals = tail[tail.molecule_id.eq(mid)].sort_values(["rank", "key"])
        entries[mid] = {"mist": mist.get(mid), "ice": ice.get(mid),
                        "tail": [g.key.tolist() for _, g in proposals.groupby("rank")]}
    out = HERE / f"{panel}_blind.json"
    data = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    if out.exists() and out.read_bytes() != data:
        raise ValueError("Changed policies for frozen panel")
    out.write_bytes(data)
    receipt = {"predictions": digest(out), "protocol": digest(HERE / "PROTOCOL.md"), "shared_head": len(common),
               "ice_only": len(ice)-len(common), "mist_only":len(mist)-len(common)}
    (HERE / f"{panel}_freeze.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def apply(original, record, policy):
    if policy in ("ice", "ice_tail"):
        front = record["ice"]
    else:
        front = record["mist"] or (record["ice"] if policy != "mist" else None)
    head = ([front] + [k for k in original if k != front])[:25] if front else original.copy()
    if policy not in ("both", "ice_tail"):
        return head
    additions = []
    for group in record["tail"]:
        keys = [k for k in group if k not in head and k not in additions]
        if len(keys) > 3 - len(additions):
            break
        additions.extend(keys)
    return head[:25-len(additions)] + additions


def score(panel):
    source, replay = [ROOT / p for p in PANELS[panel]]
    base_path = replay / "replay_ranked.csv"
    stamp = json.loads((replay / "replay_audit.json").read_bytes())
    assert digest(base_path) == stamp["final_sha"] and digest(source / "blind/casmi_blind_panel.parquet") == stamp["query_sha"]
    base = pd.read_csv(base_path, keep_default_na=False, dtype=str)
    gold = pd.read_json(source / "labels.json").set_index("molecule_id")
    path = HERE / f"{panel}_blind.json"
    receipt = json.loads((HERE / f"{panel}_freeze.json").read_bytes())
    assert digest(path) == receipt["predictions"] and digest(HERE / "PROTOCOL.md") == receipt["protocol"]
    pred = json.loads(path.read_bytes())
    assert set(base.molecule_id) == set(pred) == set(gold.index) and base.molecule_id.is_unique
    known = pd.read_parquet(replay / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    mapping = dict(zip(known.smiles, known.metric_key, strict=True))
    stats, pairs = {}, []
    for mid, smiles in base.itertuples(index=False):
        original = [mapping[s] if s in mapping else key(s) for s in smiles.split(";") if s.strip()]
        assert None not in original and len(original) <= 25
        truth = gold.at[mid, "truth_metric_key"]
        for policy in ("mist", "head", "both", "ice", "ice_tail"):
            final = apply(original, pred[mid], policy)
            pairs.append(dict(molecule_id=mid, name=gold.at[mid, "name"], policy=policy, original_rank=rank(original, truth),
                              final_rank=rank(final, truth), insertions=int(final != original)))
    paired = pd.DataFrame(pairs)
    primary = paired[paired.policy.eq("mist")].set_index("molecule_id").final_rank
    previous = ROOT / "exp11/results/retrieval/msg-aug" / f"{panel}_agreement_first.csv"
    if previous.is_file():
        reference = pd.read_csv(previous).set_index("molecule_id")
        rows = paired[paired.policy.eq("mist")].set_index("molecule_id").reindex(reference.index)
        assert rows[["original_rank", "final_rank"]].equals(reference[["original_rank", "final_rank"]])
    for policy, g in paired.groupby("policy"):
        m = summarize(g)
        m.update(leaders_gained=int((g.original_rank.ne(1) & g.final_rank.eq(1)).sum()),
                 leaders_lost=int((g.original_rank.eq(1) & g.final_rank.ne(1)).sum()),
                 rescued_names=g[g.original_rank.eq(0) & g.final_rank.gt(0)].name.tolist(),
                 lost_names=g[g.original_rank.gt(0) & g.final_rank.eq(0)].name.tolist())
        delta = summarize(g.assign(original_rank=g.molecule_id.map(primary)))
        m["delta_mrr_vs_mist"] = delta["delta_mrr"]
        m["paired_ci95_vs_mist"] = delta["paired_ci95"]
        stats[policy] = m
    paired.to_csv(HERE / f"{panel}_pairs.csv", index=False)
    (HERE / f"{panel}_score.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(panel, stats["both"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "score"])
    p.add_argument("panels", choices=PANELS, nargs="+")
    args = p.parse_args()
    for panel_name in args.panels:
        (freeze if args.action == "freeze" else score)(panel_name)

"""Freeze the fragment-rarity complement, then compare the two fixed rankings."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp23"))
from compare import PANELS, apply, digest, key, rank, summarize


def freeze():
    stamp = json.loads((HERE / "freeze.json").read_bytes())
    outputs = {}
    for panel in PANELS:
        path = HERE / f"{panel}_blind.json"
        assert digest(path) == stamp["panels"][panel]
        calls = json.loads(path.read_bytes())
        selections = {mid: dict(native=d["pooled"], rare=d["rare"]) for mid, d in calls.items()}
        out = HERE / f"{panel}_complement_blind.json"
        content = json.dumps(selections, separators=(",", ":"), sort_keys=True).encode()
        if out.exists() and out.read_bytes() != content:
            raise ValueError("Frozen complementary ranking changed")
        out.write_bytes(content)
        outputs[panel] = digest(out)
    (HERE / "complement_freeze.json").write_text(json.dumps(dict(outputs=outputs, code=digest(Path(__file__)),
                     protocol=digest(HERE / "PROTOCOL_COMPLEMENTO.md")), indent=2), encoding="utf-8")


def combined(original, native, rare, with_head):
    leader = native["ice"] or (rare["ice"] if with_head else None)
    current = ([leader] + [k for k in original if k != leader])[:25] if leader else original
    protected = []
    for group in native["tail"]:
        new = [k for k in group if k not in current and k not in protected]
        if len(new) > 3 - len(protected):
            break
        protected.extend(new)
    extra = []
    if len(protected) < 3:
        for group in rare["tail"]:
            new = [k for k in group if k not in current and k not in protected]
            if new:
                if len(new) == 1:
                    extra = new
                break
    return current[:25-len(extra)-len(protected)] + extra + protected


def score(panel, stamp):
    source, repl = (ROOT / path for path in PANELS[panel])
    if not (repl / "replay_audit.json").exists():
        return
    path = HERE / f"{panel}_complement_blind.json"
    assert digest(path) == stamp["outputs"][panel]
    calls = json.loads(path.read_bytes())
    base_path = repl / "replay_ranked.csv"
    verification = json.loads((repl / "replay_audit.json").read_bytes())
    assert digest(base_path) == verification["final_sha"] and digest(source / "blind/casmi_blind_panel.parquet") == verification["query_sha"]
    base = pd.read_csv(base_path, keep_default_na=False)
    labels = pd.read_json(source / "labels.json").set_index("molecule_id")
    assert base.molecule_id.is_unique and set(base.molecule_id) == set(calls) == set(labels.index)
    catalog = pd.read_parquet(repl / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    lookup = dict(zip(catalog.smiles, catalog.metric_key))
    rows = []
    for mid, smiles in base.itertuples(index=False):
        original = [lookup[s] if s in lookup else key(s) for s in smiles.split(";") if s]
        assert None not in original and len(original) <= 25
        native, rare = calls[mid]["native"], calls[mid]["rare"]
        previous = apply(original, native, "ice_tail")
        truth = labels.at[mid, "truth_metric_key"]
        for variant, allow_head in (("head_and_tail", True), ("tail_only", False)):
            final = combined(original, native, rare, allow_head)
            rows.append(dict(molecule_id=mid, name=labels.at[mid, "name"], policy=variant, original_rank=rank(previous, truth),
                             final_rank=rank(final, truth), base_rank=rank(original, truth), insertions=int(final != previous)))
    frame = pd.DataFrame(rows)
    results = {}
    for name, part in frame.groupby("policy"):
        metric = summarize(part)
        metric["leaders_gained"] = part[part.original_rank.ne(1) & part.final_rank.eq(1)].name.tolist()
        metric["leaders_lost"] = part[part.original_rank.eq(1) & part.final_rank.ne(1)].name.tolist()
        metric["rescued_names"] = part[part.original_rank.eq(0) & part.final_rank.gt(0)].name.tolist()
        metric["lost_names"] = part[part.original_rank.gt(0) & part.final_rank.eq(0)].name.tolist()
        results[name] = metric
    frame.to_csv(HERE / f"{panel}_complement_pairs.csv", index=False)
    (HERE / f"{panel}_complement_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(panel, [(k, round(v["delta_mrr"], 6), v["rescued_names"], v["lost_names"]) for k,v in results.items()],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("panels", nargs="*", default=list(PANELS))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        stamp = json.loads((HERE / "complement_freeze.json").read_bytes())
        assert stamp["protocol"] == digest(HERE / "PROTOCOL_COMPLEMENTO.md") and stamp["code"] == digest(Path(__file__))
        for p in args.panels:
            score(p, stamp)

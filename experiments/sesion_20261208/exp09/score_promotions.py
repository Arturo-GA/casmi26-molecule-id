"""Apply the historical and direct first-position policies to verified blind replays."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp03"))
from evaluate_rescues import key, rank, summarize

PANELS = {
    "rypar": ("exp03/panel", "exp03/base531/results"),
    "ciead": ("exp03/panel/ciead", "exp03/base531/ciead/results"),
    "myco": ("exp07/myco_panel", "exp07/base531/results"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(base, labels, predictions):
    records = []
    for mid, smiles in base.itertuples(index=False):
        original = [key(s.strip()) for s in smiles.split(";") if s.strip()]
        if not original or len(original) > 25 or None in original:
            raise ValueError(f"Incorrect base list for {mid}")
        winner = predictions.get(mid)
        promoted = ([winner] + [s for s in original if s != winner])[:25] if winner else original
        records.append(dict(molecule_id=mid, promoted=winner, original_rank=rank(original, labels[mid]),
                            final_rank=rank(promoted, labels[mid]), insertions=int(original != promoted)))
    pairs = pd.DataFrame(records)
    summary = summarize(pairs)
    summary["leaders_gained"] = int((pairs.original_rank.ne(1) & pairs.final_rank.eq(1)).sum())
    summary["leaders_lost"] = int((pairs.original_rank.eq(1) & pairs.final_rank.ne(1)).sum())
    return pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    panel = parser.parse_args().panel
    source, base_dir = (ROOT / s for s in PANELS[panel])
    results = HERE / "outputs" / panel
    base_csv = base_dir / "replay_ranked.csv"
    blind = source / "blind/casmi_blind_panel.parquet"
    audit = json.loads((base_dir / "replay_audit.json").read_bytes())
    direct = results / "predictions_blind.json"
    stamp = json.loads((results / "predictions_manifest.json").read_bytes())
    if not (digest(base_csv) == audit["final_sha"] and digest(blind) == audit["query_sha"] == stamp["query_sha256"]
            and digest(direct) == stamp["files"][direct.name]):
        raise ValueError("Inconsistent blind input, output or replay")
    base = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    labels = pd.read_json(source / "labels.json").set_index("molecule_id").truth_metric_key.to_dict()
    history = pd.read_parquet(ROOT / "exp01/results/novel" / f"{panel}_all_proposals.parquet")
    old = history[history.arm.eq("agreement")].set_index("molecule_id").smiles
    sources = {"direct": json.loads(direct.read_bytes()), "global": old.to_dict()}
    if not old.index.is_unique or not base.molecule_id.is_unique or set(base.molecule_id) != set(labels):
        raise ValueError("Inconsistent query IDs")
    report = {"base_sha256": digest(base_csv), "protocol_sha256": digest(HERE / "PROTOCOL_rank1.md")}
    for name, source_smiles in sources.items():
        winners = {mid: key(s) for mid, s in source_smiles.items()}
        if not set(winners) <= labels.keys() or None in winners.values():
            raise ValueError("Unexpected candidate or ID")
        pairs, report[name] = measure(base, labels, winners)
        pairs.to_csv(results / f"promote_{name}_paired.csv", index=False)
    (results / "promote_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

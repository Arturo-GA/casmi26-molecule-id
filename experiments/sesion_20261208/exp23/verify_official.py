"""Check each recovered rank directly against Kaggle's published CASMI scorer."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp15"))
from audit_lists import METRIC, PANELS, digest, scorer


def verify(panel):
    replay, source = PANELS[panel]
    gold = pd.read_json(source / "labels.json")[["molecule_id", "smiles"]].set_index("molecule_id")
    pairs = pd.read_csv(HERE / f"{panel}_pairs.csv")
    baseline = replay / "replay_ranked.csv"
    assert digest(baseline) == json.loads((replay / "replay_audit.json").read_bytes())["final_sha"]
    files = {"base": baseline, "ice_tail": ROOT / "exp19/competition_candidate/parity" / f"{panel}_head_tail.csv"}
    checks = ROOT / "exp17/competition_candidate/checks"
    run = "myco_native_full" if panel == "myco" else f"{panel}_two_full"
    mist = checks / run / "submission.csv"
    if mist.exists():
        receipt = json.loads((mist.parent / "receipt.json").read_bytes())
        assert receipt["base_sha256"] == digest(baseline) and receipt["output_sha256"] == digest(mist)
        if panel == "myco":
            assert digest(checks / "myco_native_gated/submission.csv") == digest(mist)
        files["mist"] = mist
    module = scorer()
    for f in ("canonicalize_smiles_to_ik14", "heavy_atom_composition"):
        module[f] = lru_cache(maxsize=None)(module[f])
    results = {}
    assert digest(METRIC) == "bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd"
    for name, path in files.items():
        frame = pd.read_csv(path, keep_default_na=False, dtype=str).set_index("molecule_id")
        assert set(frame.index) == set(gold.index) and frame.index.is_unique
        part = pairs[pairs.policy.eq("ice_tail" if name == "base" else name)].set_index("molecule_id")
        expected = part.original_rank if name == "base" else part.final_rank
        scores = {}
        for mid in gold.index:
            value = module["score"](gold.loc[[mid]].reset_index(), frame.loc[[mid]].reset_index(), "molecule_id")
            rank = round(1/value) if value else 0
            if rank != expected[mid]:
                raise ValueError(f"Official scorer rank {rank} differs from measured rank {expected[mid]} for {mid} in {name}")
            scores[mid] = value
        results[name] = dict(mrr=float(np.mean(list(scores.values()))), official_hits=sum(s > 0 for s in scores.values()),
                             firsts=sum(s == 1 for s in scores.values()), rows=len(scores), lists_sha256=digest(path))
        print(panel, name, results[name], flush=True)
    (HERE / f"{panel}_official.json").write_text(json.dumps(dict(metric_sha256=digest(METRIC), policies=results), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels", nargs="+", choices=PANELS)
    for name in parser.parse_args().panels:
        verify(name)

"""Apply the prespecified Atlas insertion to additional blind queries."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from challenge import HERE, ROOT, first, save
import rank_atlas as atlas


def tail(table, base, rank):
    groups = defaultdict(list)
    for k, (value, _) in table.items():
        if k not in base and value > 0 and rank[k] <= 5:
            groups[rank[k]].append(k)
    added = []
    for group in sorted(groups):
        batch = sorted(groups[group])
        if len(added) + len(batch) > 3:
            break
        added.extend(batch)
    return added


def receipt_for(stem):
    files = [first.HERE / "atlas" / name / (stem + ".receipt.json")
             for name in ("cache", "extension", "confirmation")]
    for p in files:
        if p.exists() and first.read(p)["state"] == "complete":
            return p
    return files[-1] if files[-1].exists() else None


def run():
    out = HERE / "blind"
    out.mkdir(exist_ok=True)
    seal = first.read(HERE / "freeze.json")
    assert first.sha(HERE / "cohort.json") == seal["cohort"]
    assert first.sha(HERE / "PROTOCOL.md") == seal["protocol"]
    code = first.sha(Path(__file__))
    scorer = atlas.fingerprints.fingerprint_scorer(np.load(atlas.fingerprints.fpnet.BITS))
    by_window, panels, missing = defaultdict(list), {}, []
    for panel, rows in first.read(HERE / "cohort.json").items():
        src = ROOT / first.PANELS[panel] / "blind/casmi_blind_panel.parquet"
        assert first.sha(src) == seal["panels"][panel]["source"]
        data = pd.read_parquet(src)
        logits, receipt = atlas.fingerprints.load_logits(panel, src, data)
        panels[panel] = data, logits, receipt["sha256"]
        for mid, row in rows.items():
            by_window[row["formula"] + "_" + row["sign"]].append((panel, mid, row))
    for stem, group in by_window.items():
        meta = receipt_for(stem)
        if meta is None:
            missing.append(stem)
            continue
        record = first.read(meta)
        deps = dict(receipt=first.sha(meta), code=code, parent_code=first.sha(first.HERE / "rank_atlas.py"), cohort=seal["cohort"])
        bank = None
        for panel, mid, row in group:
            data, logits, logit_hash = panels[panel]
            path = out / (panel + "_" + mid + ".json")
            dependency = dict(deps, logits=logit_hash)
            if path.exists() and first.read(path)["deps"] == dependency:
                continue
            output = dict(panel=panel, mid=mid, state=record["state"], deps=dependency)
            if record["state"] == "complete":
                if bank is None:
                    f = meta.parent / record["rows"]
                    assert first.sha(f) == record["files"][record["rows"]]
                    bank = atlas.profiles(dict(record, rows=str(f.resolve())))
                cutoff = row["neutral_mass"] + (first.PROTON if row["sign"] == "pos" else -first.PROTON) - 1.5
                for arm, who in (("real", mid), ("donor", row["donor"])):
                    part = data[data.molecule_id.eq(who) & data.adduct.eq(first.ADDUCT[row["sign"]])]
                    table = atlas.scores(bank, part, cutoff)
                    decision = atlas.decide(table, scorer, logits.get(who), row)
                    output[arm] = dict(consensus=decision["consensus"], ranks=decision["ranks"],
                                       inserted=tail(table, row["base"], decision["ranks"]))
            atlas.save(path, output)
            print(panel, mid, stem, output["state"], flush=True)
    if not missing:
        files = {p.name: first.sha(p) for p in out.glob("*.json")}
        assert len(files) == sum(r["count"] for r in seal["panels"].values())
        atlas.save(HERE / "prediction_freeze.json", dict(files=files, cohort=seal["cohort"], code=code))
    print("Pending receipts", missing, flush=True)


if __name__ == "__main__":
    run()

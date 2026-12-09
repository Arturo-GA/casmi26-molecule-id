"""Freeze an additional blind cohort and skip atlas downloads already verified in Exp61."""
from collections import Counter
from hashlib import blake2b
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp61"))
import prepare as first


def save(path, item):
    path.write_text(json.dumps(item, indent=2), encoding="utf8")


def run():
    previous = first.read(first.HERE / "cohort.json")
    prior = {mid for records in previous.values() for mid in records}
    cases, needed, stamps = {}, {}, {}
    for panel, folder in first.PANELS.items():
        src = ROOT / folder / "blind/casmi_blind_panel.parquet"
        assert first.sha(src) == first.read(src.parent / "blind_manifest.json")["sha256"]
        frames = dict(tuple(pd.read_parquet(src).groupby("molecule_id")))
        smiles, base, p = first.lists(panel)
        order = sorted(set(base) - prior, key=lambda k: blake2b(("62:" + k).encode(), digest_size=12).digest())
        cases[panel], needed[panel] = {}, []
        for mid in order:
            candidates = [s for s in smiles[mid] if s]
            assert [first.key(s) for s in candidates[:3]] == base[mid][:3]
            hypotheses = [first.formula(s) for s in candidates[:3]]
            common = [f for f, n in Counter(i[0] for i in hypotheses if i[0]).items() if n >= 2]
            if not common:
                continue
            target, = common
            mass = next(m for f, m in hypotheses if f == target)
            for sign, adduct in first.ADDUCT.items():
                views = frames[mid][frames[mid].adduct.eq(adduct)]
                if views.empty:
                    continue
                offset = first.PROTON if sign == "neg" else -first.PROTON
                obs = float(views.precursor_mz.median()) + offset
                if abs(obs - mass) > max(.003, abs(mass) * 15e-6):
                    continue
                donors = []
                for other, group in frames.items():
                    if other == mid:
                        continue
                    pos = group[group.adduct.eq(adduct)]
                    if len(pos):
                        diff = abs(float(pos.precursor_mz.median()) + offset - obs)
                        if diff > .03:
                            donors.append((diff, other))
                cases[panel][mid] = dict(formula=target, neutral_mass=obs, sign=sign, base=base[mid],
                                          smiles=candidates, views=len(views), donor=min(donors)[1] if donors else None)
                filename = target + "_" + sign + ".receipt.json"
                receipts = [first.HERE / "atlas" / cache / filename for cache in ("cache", "extension")]
                if not any(path.exists() and first.read(path)["state"] == "complete" for path in receipts):
                    needed[panel].append(dict(formula=target, sign=sign))
                break
            if len(cases[panel]) == 8 and panel != "mfsa":
                break
        stamps[panel] = dict(source=first.sha(src), base=first.sha(p), count=len(cases[panel]))
    assert not any(prior & set(group) for group in cases.values())
    save(HERE / "cohort.json", cases)
    save(HERE / "requests.json", needed)
    save(HERE / "freeze.json", dict(cohort=first.sha(HERE / "cohort.json"), requests=first.sha(HERE / "requests.json"),
         protocol=first.sha(HERE / "PROTOCOL.md"), first=first.sha(first.HERE / "cohort.json"), panels=stamps))
    print(stamps, {panel:len(group) for panel,group in needed.items()}, flush=True)


if __name__ == "__main__":
    run()

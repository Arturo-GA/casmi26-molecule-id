"""Score the six prespecified oversized Atlas windows using the frozen ranking function."""
from pathlib import Path

import numpy as np
import pandas as pd
import rank_atlas as atlas
from prepare import ADDUCT, HERE, PANELS, PROTON, ROOT, read, sha

EXT = HERE / "atlas/extension"
OUT = HERE / "extended"


def run():
    OUT.mkdir(exist_ok=True)
    initial = read(HERE / "prediction_freeze.json")
    assert initial["code"] == sha(HERE / "rank_atlas.py") and initial["cohort"] == sha(HERE / "cohort.json")
    scorer = atlas.fingerprints.fingerprint_scorer(np.load(atlas.fingerprints.fpnet.BITS))
    awaiting = []
    for panel, rows in read(HERE / "cohort.json").items():
        data = logits = None
        for mid, row in rows.items():
            name = panel + "_" + mid + ".json"
            first = HERE / "blind" / name
            assert sha(first) == initial["files"][name]
            old = read(first)
            if old["state"] == "complete":
                (OUT / name).write_bytes(first.read_bytes())
                continue
            stem = row["formula"] + "_" + row["sign"]
            path = EXT / (stem + ".receipt.json")
            assert "exceeds remaining allowance" in read(atlas.CACHE / path.name)["error"]
            if not path.exists():
                awaiting.append(stem)
                continue
            record = read(path)
            deps = dict(initial=sha(first), receipt=sha(path), code=sha(Path(__file__)),
                        parent=initial["code"], protocol=sha(HERE / "EXTENSION.md"))
            dest = OUT / name
            if dest.exists() and read(dest)["deps"] == deps:
                continue
            output = dict(deps=deps, state=record["state"], panel=panel, mid=mid, formula=row["formula"])
            if record["state"] == "complete":
                if data is None:
                    src = ROOT / PANELS[panel] / "blind/casmi_blind_panel.parquet"
                    assert sha(src) == read(HERE / "freeze.json")["panels"][panel]["query"]
                    data = pd.read_parquet(src)
                    logits, receipt = atlas.fingerprints.load_logits(panel, src, data)
                assert receipt["sha256"] == old["deps"]["logits"]
                filename = record["rows"]
                assert sha(EXT / filename) == record["files"][filename]
                bank = atlas.profiles(dict(record, rows=str((EXT / filename).resolve())))
                cutoff = row["neutral_mass"] + (PROTON if row["sign"] == "pos" else -PROTON) - 1.5
                for channel, group in (("real", mid), ("donor", row["donor"])):
                    part = data[data.molecule_id.eq(group) & data.adduct.eq(ADDUCT[row["sign"]])]
                    table = atlas.scores(bank, part, cutoff)
                    output[channel] = atlas.decide(table, scorer, logits.get(group), row)
            atlas.save(dest, output)
            print(panel, mid, stem, output["state"], flush=True)
    if not awaiting:
        files = {p.name: sha(p) for p in OUT.glob("*.json")}
        assert set(files) == set(initial["files"])
        atlas.save(HERE / "extended_freeze.json", dict(files=files, cohort=initial["cohort"],
                   code=initial["code"], extension=sha(Path(__file__)), protocol=sha(HERE / "EXTENSION.md")))
    print("Pending oversized windows", awaiting, flush=True)


if __name__ == "__main__":
    run()

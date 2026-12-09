"""Materialize validated per-model ranks ahead of any label join."""

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cohort import HERE, ROOT, first
from download import cached

sys.path.insert(0, str(ROOT / "exp68"))
import rank_compared as common
from head import guards, unique_top


def model_bank(path, formula, sign, model):
    marker = model.upper() + " prediction"
    counts = Counter()
    smiles, offsets, masses, weights = [], [0], [], []
    with path.open("rb", buffering=1024*1024) as file:
        def validated():
            for row in common.mgf_rows(file, formula, first.ADDUCT[sign], path.stat().st_size, counts):
                if dict(row["headers"]).get("DESCRIPTION") != marker:
                    raise ValueError("Wrong simulator in " + str(path))
                yield row
        for s, group in groupby(validated(), key=lambda r: r["smiles"]):
            mz, w = common.scoring.energy_profile(group)
            smiles.append(s)
            offsets.append(offsets[-1] + len(w))
            masses.append(mz)
            weights.append(w)
    assert len(smiles) == len(set(smiles)) and smiles
    return (smiles, np.array(offsets), np.concatenate(masses), np.concatenate(weights)), counts


def input_record(model, pair):
    rec = cached(model, pair)
    if rec:
        return rec
    file = HERE / model / ("_".join(pair) + ".json")
    if file.exists():
        rec = first.read(file)
        if rec["state"] == "complete":
            rec["file"] = file.with_suffix(".mgf").relative_to(ROOT).as_posix()
        return rec


def run(model):
    cohort = first.read(HERE / "cohort.json")
    seal = first.read(HERE / "cohort_freeze.json")
    assert seal["cohort"] == first.sha(HERE / "cohort.json")
    groups = defaultdict(list)
    frames = {}
    for panel, mids in cohort.items():
        path = ROOT / first.PANELS[panel] / "blind/casmi_blind_panel.parquet"
        assert first.sha(path) == seal["sources"][panel]["spectra"]
        frames[panel] = pd.read_parquet(path)
        for mid, row in mids.items():
            groups[row["formula"], row["sign"]].append((panel, mid, row))
    dest = HERE / ("ranks_" + model)
    dest.mkdir(exist_ok=True)
    for pair, records in groups.items():
        out = dest / ("_".join(pair) + ".json")
        rec = input_record(model, pair)
        if not rec or rec["state"] == "failed":
            continue
        deps = dict(raw=rec.get("sha256"), batch=seal["cohort"], code=first.sha(Path(__file__)))
        if out.exists() and first.read(out)["deps"] == deps:
            continue
        bank, counts = None, {}
        if rec["state"] == "complete":
            file = ROOT / rec["file"]
            assert first.sha(file) == rec["sha256"]
            bank, counts = model_bank(file, *pair, model)
        result = {}
        for panel, mid, r in records:
            result[mid] = {}
            frame = frames[panel]
            cutoff = r["neutral_mass"] + (1 if r["sign"] == "pos" else -1)*first.PROTON - 1.5
            for name, identity in (("real", mid), ("donor", r["donor"])):
                view = frame[frame.molecule_id.eq(identity) & frame.adduct.eq(first.ADDUCT[r["sign"]])]
                assert len(view)
                result[mid][name] = common.query_ranks(bank, view, cutoff)[1] if bank else {}
        common.scoring.save(out, dict(deps=deps, state=rec["state"], counts=counts, rows=result))
        print(model, *pair, len(result), flush=True)


def freeze():
    cohort = first.read(HERE / "cohort.json")
    base_file = ROOT / "exp64/blind.json"
    assert first.sha(base_file) == first.read(base_file.with_name("freeze.json"))["blind"]
    ranks = first.read(base_file)
    protected = guards()
    out = {}
    source_hashes = {}
    for panel, group in cohort.items():
        for mid, row in group.items():
            models = {}
            for model in ("iceberg", "glacier"):
                path = HERE / ("ranks_" + model) / (row["formula"] + "_" + row["sign"] + ".json")
                if not path.exists():
                    return False
                source_hashes[path.relative_to(HERE).as_posix()] = first.sha(path)
                models[model] = first.read(path)
            base = ranks[panel][mid]["actual"]["frnet_ice_tail"]
            arms = {}
            for origin in ("real", "donor"):
                ice, glacier = [models[m]["rows"][mid][origin] for m in ("iceberg", "glacier")]
                for arm, ratings in (("ice", [ice]), ("glacier", [glacier]), ("consensus", [ice, glacier])):
                    add = common.select(base, *ratings)
                    tops = [unique_top(t) for t in ratings]
                    top = tops[0] if mid not in protected and len(set(tops)) == 1 and tops[0] in base[1:5] else None
                    arms[origin + "_" + arm] = dict(tail=base[:25-len(add)] + add, promote=top,
                                                      head=([top] + [v for v in base if v != top]) if top else base)
            out[mid] = dict(panel=panel, base=base, available={m: r["state"] == "complete" for m,r in models.items()}, arms=arms)
    assert len(out) == 36
    common.scoring.save(HERE / "freeze.json", dict(protocol=first.sha(HERE / "PROTOCOL.md"), sources=source_hashes,
                         base=first.sha(base_file), cohort=first.sha(HERE / "cohort_freeze.json"), rows=out))
    return True


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        if not freeze():
            raise SystemExit("Waiting for all model windows.")
    else:
        run(sys.argv[1])

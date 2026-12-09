"""Score both real and donated queries against the model-verified public atlas."""

from collections import Counter, defaultdict
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "exp57/numba_cache"))
sys.path[:0] = [str(ROOT / "exp62"), str(ROOT / "exp61/atlas"), str(ROOT / "exp61")]
from challenge import first
from fetch_atlas import mgf_rows
import rank_atlas as scoring
from rank import receipt_for


def glacier_bank(path, formula, sign):
    counts = Counter()
    smiles, offsets, masses, intensities = [], [0], [], []
    with path.open("rb", buffering=1024*1024) as handle:
        rows = mgf_rows(handle, formula, first.ADDUCT[sign], path.stat().st_size, counts)
        def checked():
            for row in rows:
                if dict(row["headers"]).get("DESCRIPTION") != "GLACIER prediction":
                    raise ValueError("Wrong model marker in " + path.name)
                yield row
        for s, records in groupby(checked(), key=lambda r: r["smiles"]):
            m, w = scoring.energy_profile(records)
            smiles.append(s)
            masses.append(m)
            intensities.append(w)
            offsets.append(offsets[-1] + len(w))
    if len(smiles) != len(set(smiles)):
        raise ValueError("Non-contiguous SMILES groups in " + path.name)
    return (smiles, np.asarray(offsets), np.concatenate(masses), np.concatenate(intensities)), counts


def query_ranks(bank, group, cutoff):
    scores = scoring.scores(bank, group, cutoff)
    raw = scoring.ranks({k: v for k, (v, _) in scores.items()})
    return raw, {k: r for k, r in raw.items() if r <= 5 and scores[k][0] > 0}


def select(base, *tops):
    keys = set.intersection(*(set(r) for r in tops)) - set(base)
    grouped = defaultdict(list)
    for k in keys:
        grouped[sum(1 / (10 + r[k]) for r in tops)].append(k)
    added = []
    for value in sorted(grouped, reverse=True):
        group = sorted(grouped[value])
        if len(added) + len(group) > 3:
            break
        added.extend(group)
    return added


def main():
    out = HERE / "blind"
    out.mkdir(exist_ok=True)
    sources = ROOT / "exp62"
    cohort = first.read(sources / "cohort.json")
    assert first.sha(sources / "cohort.json") == first.read(sources / "freeze.json")["cohort"]
    current = ROOT / "exp64/blind.json"
    mfpath = sources / "native_mfsa/blind_pubchem/blind_decisions.json"
    assert first.sha(current) == first.read(current.with_name("freeze.json"))["blind"]
    assert first.sha(mfpath) == first.read(mfpath.with_name("predictions_freeze.json"))["decisions_sha256"]
    other, mfsa = first.read(current), first.read(mfpath)
    groups = defaultdict(list)
    frames = {}
    for panel, queries in cohort.items():
        p = ROOT / first.PANELS[panel] / "blind/casmi_blind_panel.parquet"
        assert first.sha(p) == first.read(sources / "freeze.json")["panels"][panel]["source"]
        frames[panel] = pd.read_parquet(p)
        for mid, row in queries.items():
            base = (mfsa[mid]["all_pubchem_and_main_pool"]["base"] if panel == "mfsa"
                    else other[panel][mid]["actual"]["frnet_ice_tail"])
            groups[(row["formula"], row["sign"])].append((panel, mid, row, base))
    fingerprint = first.sha(Path(__file__))
    frozen = {}
    for (formula, sign), group in groups.items():
        stem = formula + "_" + sign
        recpath = HERE / "raw" / (stem + ".json")
        if not recpath.exists():
            continue
        rec = first.read(recpath)
        if rec["state"] == "failed":
            continue
        ice_path = receipt_for(stem)
        ice_rec = first.read(ice_path)
        assert ice_rec["state"] == "complete"
        deps = dict(code=fingerprint, glacier=first.sha(recpath), ice=first.sha(ice_path),
                    prior=first.sha(current), mfsa=first.sha(mfpath))
        dest = out / (stem + ".json")
        if dest.exists() and first.read(dest)["deps"] == deps:
            frozen[dest.name] = first.sha(dest)
            continue
        ice_file = ice_path.parent / ice_rec["rows"]
        assert first.sha(ice_file) == ice_rec["files"][ice_rec["rows"]]
        ice = scoring.profiles(dict(ice_rec, rows=str(ice_file.resolve())))
        glacier, counts = None, {}
        if rec["state"] == "complete":
            p = recpath.with_suffix(".mgf")
            assert first.sha(p) == rec["sha256"] and p.stat().st_size == rec["bytes"]
            glacier, counts = glacier_bank(p, formula, sign)
        predictions = {}
        for panel, mid, row, base in group:
            result = dict(base=base, panel=panel, formula=formula, sign=sign)
            cutoff = row["neutral_mass"] + first.PROTON * (1 if sign == "pos" else -1) - 1.5
            frame = frames[panel]
            previous = first.read(sources / "blind" / (panel + "_" + mid + ".json"))
            for arm, who in (("real", mid), ("donor", row["donor"])):
                scan = frame[frame.molecule_id.eq(who) & frame.adduct.eq(first.ADDUCT[sign])]
                irank, itop = query_ranks(ice, scan, cutoff)
                if irank != previous[arm]["ranks"]:
                    raise ValueError("ICEBERG ranks disagree with Exp62 in " + mid)
                grank, gtop = query_ranks(glacier, scan, cutoff) if glacier else ({}, {})
                result[arm] = dict(ice=select(base, itop), glacier=select(base, gtop),
                                   consensus=select(base, itop, gtop), grank=grank, itop=itop, gtop=gtop)
            predictions[mid] = result
        scoring.save(dest, dict(deps=deps, glacier_state=rec["state"], counts=counts, rows=predictions))
        frozen[dest.name] = first.sha(dest)
        print(stem, rec["state"], len(predictions), flush=True)
    if len(frozen) == len(groups):
        scoring.save(HERE / "freeze.json", dict(files=frozen, code=fingerprint, cohort=first.sha(sources / "cohort.json"),
                     protocol=first.sha(HERE / "PROTOCOL.md")))
    print(len(frozen), "of", len(groups), flush=True)


if __name__ == "__main__":
    main()

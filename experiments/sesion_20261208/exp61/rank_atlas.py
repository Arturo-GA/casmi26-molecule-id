"""Rank complete atlas formula windows and record blind insertions before unblinding."""
import gzip
import json
import os
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import ADDUCT, HERE, PANELS, PROTON, ROOT, key, read, sha

os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "exp57/numba_cache"))
sys.path.insert(0, str(ROOT / "exp55"))
import score as fingerprints
from sim_core import compare_rows, prepare_scan

CACHE = HERE / "atlas/cache"
OUT = HERE / "blind"


def save(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    stage.replace(path)


def energy_profile(records):
    merged = {}
    energies = set()
    for row in records:
        energy = row["collision_energy_ev"]
        if energy in energies:
            raise ValueError("Duplicate energy in one atlas structure")
        energies.add(energy)
        mz = np.array(row["mz"])
        weight = np.array(row["intensity"])
        valid = (mz > 0) & (weight > 0) & np.isfinite(mz) & np.isfinite(weight)
        if not valid.any():
            continue
        bins, inv = np.unique(np.rint(mz[valid] * 100).astype(int), return_inverse=True)
        intensity = np.bincount(inv, weights=weight[valid])
        intensity /= intensity.max()
        for b, value in zip(bins, intensity):
            merged[b] = merged.get(b, 0.0) + value
    bins = sorted(merged)
    return np.array(bins, dtype=float) / 100, np.sqrt([merged[b] for b in bins])


def profiles(receipt):
    smiles, offsets, mz, weights = [], [0], [], []
    with gzip.open(CACHE / receipt["rows"], "rb") as file:
        for smi, rows in groupby(map(json.loads, file), key=lambda r: r["smiles"]):
            m, w = energy_profile(rows)
            smiles.append(smi)
            mz.append(m)
            weights.append(w)
            offsets.append(offsets[-1] + len(w))
    assert len(smiles) == len(set(smiles)) == receipt["summary"]["unique_smiles"]
    return smiles, np.array(offsets), np.concatenate(mz), np.concatenate(weights)


def scores(bank, rows, cutoff):
    smi, offsets, mz, weights = bank
    ids = np.arange(len(smi))
    scans = [prepare_scan(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities)
             for r in rows.itertuples()]
    scans = [(m, v) for m, v in scans if len(m)]
    if not scans:
        return {}
    values = sum(compare_rows(ids, offsets, mz, weights, m, v, cutoff) for m, v in scans) / len(scans)
    table = {}
    for s, value in zip(smi, values):
        ident = key(s)
        if ident and (ident not in table or value > table[ident][0]):
            table[ident] = (float(value), s)
    return table


def ranks(table):
    return pd.Series(table, dtype=float).rank(ascending=False, method="max").astype(int).to_dict()


def unique_best(proposals):
    if not proposals:
        return None
    best = max(proposals.values())
    ties = [k for k, v in proposals.items() if abs(v - best) < 1e-12]
    return ties[0] if len(ties) == 1 else None


def decide(spec, fp, logits, row):
    arank = ranks({k: v[0] for k, v in spec.items()})
    union = {k: v[1] for k, v in spec.items() if arank[k] <= 25}
    for s in row["smiles"]:
        if s and key(s):
            union[key(s)] = s
    fvalues = {k: fp(s, logits) for k, s in union.items()}
    frank = ranks({k: v for k, v in fvalues.items() if v is not None})
    base = set(row["base"])
    eligible = {k: v for k, (v, _) in spec.items() if k not in base and v > 0}
    both = {k: 1/(10 + arank[k]) + 1/(10 + frank[k])
            for k in eligible if arank[k] <= 5 and frank.get(k, 26) <= 5}
    return dict(consensus=unique_best(both), atlas=unique_best(eligible),
                ranks=arank, fp_ranks=frank)


def run():
    OUT.mkdir(exist_ok=True)
    frozen = read(HERE / "freeze.json")
    assert sha(HERE / "cohort.json") == frozen["selection"]
    assert sha(HERE / "PROTOCOL.md") == frozen["protocol"]
    fp = fingerprints.fingerprint_scorer(np.load(fingerprints.fpnet.BITS))
    code = sha(Path(__file__))
    missing = []
    for panel, cases in read(HERE / "cohort.json").items():
        src = ROOT / PANELS[panel] / "blind/casmi_blind_panel.parquet"
        assert sha(src) == frozen["panels"][panel]["query"]
        data = pd.read_parquet(src)
        logits, receipt = fingerprints.load_logits(panel, src, data)
        for mid, row in cases.items():
            stem = row["formula"] + "_" + row["sign"]
            meta = CACHE / (stem + ".receipt.json")
            if not meta.exists():
                missing.append(stem)
                continue
            record = read(meta)
            dest = OUT / (panel + "_" + mid + ".json")
            deps = dict(code=code, cohort=frozen["selection"], source=sha(meta), logits=receipt["sha256"])
            if dest.exists() and read(dest)["deps"] == deps:
                continue
            output = dict(deps=deps, state=record["state"], panel=panel, mid=mid, formula=row["formula"])
            if record["state"] == "complete":
                assert sha(CACHE / record["rows"]) == record["files"][record["rows"]]
                bank = profiles(record)
                cutoff = row["neutral_mass"] + (PROTON if row["sign"] == "pos" else -PROTON) - 1.5
                for channel, group in (("real", mid), ("donor", row["donor"])):
                    part = data[data.molecule_id.eq(group) & data.adduct.eq(ADDUCT[row["sign"]])]
                    table = scores(bank, part, cutoff)
                    output[channel] = decide(table, fp, logits.get(group), row)
            save(dest, output)
            print(panel, mid, stem, output["state"], len(output.get("real", {}).get("ranks", {})), flush=True)
    if not missing:
        files = {p.name: sha(p) for p in OUT.glob("*.json")}
        assert len(files) == sum(v["count"] for v in frozen["panels"].values())
        save(HERE / "prediction_freeze.json", dict(files=files, cohort=frozen["selection"], code=code))
    print("Missing formula receipts", missing, flush=True)


if __name__ == "__main__":
    run()

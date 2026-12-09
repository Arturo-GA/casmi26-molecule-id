"""Acquisition-overlap sensitivity of the frozen Exp64 decisions."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "research_wide"))
from enveda_transfer import characterize, FIELDS, PANELS, sha256
sys.path.insert(0, str(ROOT / "exp23"))
from scaffold_sensitivity import family

ARMS = ["baseline_rank", "actual_frnet_rank", "exp19_rank", "donor_frnet_ice_tail_rank"]
MODES = {"[M+H]+", "[M-H]-"}


def describe(data):
    out = []
    for mid, group in characterize(data).groupby("molecule_id"):
        g = group[group.adduct.isin(MODES)]
        if g.empty:
            continue
        fam = set(g.instrument_family.dropna())
        if len(fam) != 1:
            raise ValueError("Ambiguous instrument for " + str(mid))
        out.append(dict(mid=mid, peaks=g.groupby("adduct").peaks.median().to_dict(),
                        mass=g.mass.median(), instrument=fam.pop()))
    return out


def delta_table(pairs, weights):
    w = pd.Series(weights, dtype=float).reindex(pairs.index, fill_value=0)
    active = pairs.loc[w.gt(0)].copy()
    if active.empty:
        return {}
    active["w"] = w[active.index]
    blocks = active.groupby("family").w.sum()
    result = {}
    for name in ARMS:
        def rr(column):
            x = active[column]
            return 1 / x.where(x.between(1, 25), np.inf)
        active["wd"] = (rr("actual_frnet_ice_tail_rank") - rr(name)) * active.w
        effects = active.groupby("family").wd.sum().reindex(blocks.index)
        rng = np.random.default_rng(6402)
        draw = rng.integers(len(blocks), size=(10000, len(blocks)))
        stats = effects.to_numpy()[draw].sum(1) / blocks.to_numpy()[draw].sum(1)
        result[name] = dict(mean=float(effects.sum() / blocks.sum()), family_ci95=np.quantile(stats, [.025, .975]).tolist())
    return dict(active=len(active), families=len(blocks), effective_n=float(w.sum()**2 / (w*w).sum()),
                largest_weight_fraction=float(w.max()/w.sum()),
                source_weights=(active.groupby("panel").w.sum() / w.sum()).to_dict(), deltas=result)


def match(public, external, pairs, strict):
    weights, failures, by_mode = Counter(), Counter(), Counter()
    for x in public:
        neighbors = []
        for y in external:
            if (strict and x["instrument"] != y["instrument"]) or x["peaks"].keys() != y["peaks"].keys():
                continue
            ratios = [abs(np.log(x["mass"]/y["mass"])) / np.log(1.25)]
            ratios.extend(abs(np.log(x["peaks"][mode]/y["peaks"][mode]))/np.log(2) for mode in x["peaks"])
            if max(ratios) <= 1:
                neighbors.append((sum(ratios), y["mid"]))
        if len(neighbors) < 3:
            failures[len(neighbors)] += 1
            continue
        used = sorted(neighbors)[:5]
        for _, mid in used:
            weights[mid] += 1 / len(used)
        by_mode[" ".join(sorted(x["peaks"]))] += 1
    return dict(matched=sum(by_mode.values()), by_mode=dict(by_mode), insufficient_neighbors=dict(failures),
                sensitivity=delta_table(pairs, weights))


def main():
    public_path = Path(r"C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\data\train.parquet")
    ex = pq.read_table(public_path, columns=["inchikey14"] + FIELDS,
                       filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas().rename(columns={"inchikey14": "molecule_id"})
    public, observed, labels = describe(ex), [], {}
    for panel in PANELS.values():
        observed.extend(describe(pd.read_parquet(panel / "blind/casmi_blind_panel.parquet")))
        labels.update({r["molecule_id"]: family(r["smiles"]) for r in json.loads((panel / "labels.json").read_bytes())})
    pairs = pd.read_csv(HERE / "paired.csv").set_index("mid")
    pairs["family"] = pairs.index.map(labels)
    assert len(observed) == len(pairs) == len(labels) == 294 and pairs.family.notna().all()
    out = dict(public_all=ex.molecule_id.nunique(), public_with_supported_views=len(public), external=len(observed),
               paired_sha256=sha256(HERE / "paired.csv"), protocol_sha256=sha256(HERE / "transport_protocol.md"),
               same_instrument=match(public, observed, pairs, True),
               across_instruments=match(public, observed, pairs, False))
    (HERE / "transport.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    for name in ["same_instrument", "across_instruments"]:
        print(name, out[name], flush=True)


if __name__ == "__main__":
    main()

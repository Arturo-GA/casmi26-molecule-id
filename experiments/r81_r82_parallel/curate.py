"""Construct training manifests from the official train, with the evaluation scaffolds sealed."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / ".cache/r81_r82"
R80 = HERE.parent / "r80_v589_polarity"
sys.path.insert(0, str(R80))
from prepare import CACHE as R80_CACHE, IDENTITIES, STRUCTURES, closure, save_json, sha


def allowed_smiles():
    panel = json.loads((R80 / "panel.json").read_bytes())
    assert sha(R80_CACHE / "mask.json") == panel["mask"]
    assert sha(R80_CACHE / "evaluation_only.csv") == panel["truth"]
    scaffolds = set(pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["scaffold"]).scaffold)
    mask = json.loads((R80_CACHE / "mask.json").read_bytes())["spectra"]
    refs = pd.read_parquet(IDENTITIES).merge(pd.read_parquet(STRUCTURES, columns=["smiles", "scaffold_group", "inchikey14"]),
                                            left_on="normalized_smiles", right_on="smiles", validate="one_to_one")
    blocked = refs.scaffold_group.isin(scaffolds) | refs.group_token.isin(mask["groups"])
    aliases = closure(refs, set(refs.loc[blocked, "metric_key"].dropna()) | set(mask["keys"]))
    refs = refs[~refs.group_token.isin(aliases.group_token) & ~refs.inchikey14.isin(aliases.inchikey14)
                & ~refs.metric_key.isin(aliases.metric_key) & ~refs.scaffold_group.isin(scaffolds)].dropna().copy()
    refs = refs[refs.scaffold_group.ge(0)]
    for name in ["metric_key", "inchikey14", "group_token"]:
        refs = refs[refs.groupby(name).scaffold_group.transform("nunique").eq(1)]
    assert set(refs.scaffold_group).isdisjoint(scaffolds)
    assert set(refs.metric_key).isdisjoint(mask["keys"]) and set(refs.inchikey14).isdisjoint(mask["raw"])
    return refs.set_index("normalized_smiles")[["metric_key", "scaffold_group"]], panel


def selected_rows(refs, adducts):
    src = pq.ParquetFile(ROOT / "data/train.parquet")
    offset, parts = 0, []
    for rg in range(src.num_row_groups):
        frame = src.read_row_group(rg, columns=["normalized_smiles", "instrument_type", "ingest_lib", "ionization_mode",
                                                "adduct", "collision_energy_ev", "collision_energy_orig_units",
                                                "precursor_mz", "num_peaks"]).to_pandas()
        frame.index = np.arange(offset, offset + len(frame))
        offset += len(frame)
        frame = frame[frame.instrument_type.eq("timsTOF") & frame.ingest_lib.eq("enveda-180") &
                      frame.adduct.isin(adducts) & frame.normalized_smiles.isin(refs.index)].copy()
        if frame.empty:
            continue
        assert np.array_equal(np.where(frame.adduct.str.endswith("+"), "positive", "negative"), frame.ionization_mode)
        frame["row"] = frame.index
        frame["ev"] = [float(v[0]) if u == "eV" and v is not None and len(v) == 1 else -1.
                       for v, u in zip(frame.collision_energy_ev, frame.collision_energy_orig_units)]
        frame["ad"] = frame.adduct.map(adducts)
        parts.append(frame[["row", "normalized_smiles", "ev", "ad", "precursor_mz", "num_peaks"]])
    return pd.concat(parts, ignore_index=True).join(refs, on="normalized_smiles", validate="many_to_one")


def take_sample(frame, limit, seed):
    frame = frame.sort_values("metric_key")
    if len(frame) > limit:
        frame = frame.iloc[np.random.default_rng(seed).choice(len(frame), limit, replace=False)]
    return frame.sort_values("row").reset_index(drop=True)


def save_rows(name, frame, fields):
    validation = frame.scaffold_group.map(lambda x: hashlib.sha256(f"R81R82|scaffold|{int(x)}".encode()).digest()[0] < 38)
    assert frame.metric_key.is_unique and frame.groupby("scaffold_group")[["metric_key"]].size().sum() == len(frame)
    assert set(frame.loc[validation, "scaffold_group"]).isdisjoint(frame.loc[~validation, "scaffold_group"])
    arrays = {k: frame[k].to_numpy(np.int32) for k in fields}
    arrays["validation"] = validation.to_numpy(np.uint8)
    path = CACHE / (name + ".npz")
    np.savez_compressed(path, **arrays)
    return dict(n=len(frame), fit=int((~validation).sum()), validation=int(validation.sum()),
                scaffolds=int(frame.scaffold_group.nunique()), sha256=sha(path))


def main():
    from features import ADDUCTS
    CACHE.mkdir(parents=True, exist_ok=True)
    refs, panel = allowed_smiles()
    assert sha(ROOT / "data/train.parquet") == panel["train"]
    adducts = {a: i for i, a in enumerate(ADDUCTS)}
    rows = selected_rows(refs, adducts)
    distinct = rows.sort_values("row").drop_duplicates(["metric_key", "ad"]).copy()
    distinct["label"] = np.left_shift(1, distinct.ad.to_numpy(np.int32))
    ad = distinct.groupby("metric_key", as_index=False).agg(row=("row", "min"), label=("label", "sum"), scaffold_group=("scaffold_group", "first"))
    ad = take_sample(ad, 120000, 8101)
    pair = rows[rows.ad.eq(adducts["[M+H]+"]) & rows.ev.isin([40., 60.]) & rows.num_peaks.ge(5)].copy()
    pair = pair.sort_values(["num_peaks", "row"], ascending=[False, True]).drop_duplicates(["normalized_smiles", "ev"])
    lo = pair[pair.ev.eq(40.)]
    hi = pair[pair.ev.eq(60.)][["normalized_smiles", "row", "precursor_mz", "num_peaks"]]
    both = lo.merge(hi, on="normalized_smiles", suffixes=("", "_hi"), validate="one_to_one")
    both = both[(both.precursor_mz - both.precursor_mz_hi).abs() <= np.maximum(.003, both.precursor_mz * 15e-6)].copy()
    both["support"] = np.minimum(both.num_peaks, both.num_peaks_hi)
    both = both.sort_values(["support", "row"], ascending=[False, True]).drop_duplicates("metric_key")
    both = take_sample(both, 50000, 8201)
    assert (both.row != both.row_hi).all()
    audit = dict(protocol=sha(HERE / "PROTOCOL.txt"), train=panel["train"], mask=panel["mask"], protected_scaffolds=panel["scaffolds"],
                 r81=save_rows("r81", ad, ["row", "label"]), r82=save_rows("r82", both, ["row", "row_hi"]))
    save_json(HERE / "training.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()

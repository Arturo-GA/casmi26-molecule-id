"""Read-only census of data/train.parquet: per source x instrument x polarity x adduct x CE.
Reads only small metadata columns. Writes JSON to the scratch folder given as argv[2]."""
import json
import sys
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

t0 = time.time()
path, out = sys.argv[1], sys.argv[2]
cols = ["ingest_lib", "ionization_mode", "instrument_type", "adduct", "inchikey14",
        "collision_energy_ev", "num_peaks", "precursor_mz", "base_peak_intensity"]
tab = pq.read_table(path, columns=cols)
n = tab.num_rows
df = tab.drop(["collision_energy_ev"]).to_pandas()

ce = tab.column("collision_energy_ev").combine_chunks()
ce_len = pc.list_value_length(ce).to_numpy(zero_copy_only=False)
ce_len = np.nan_to_num(ce_len.astype(float), nan=0).astype(int)
flat = pc.list_flatten(ce).to_numpy(zero_copy_only=False)
offs = ce.offsets.to_numpy()
first = np.full(n, np.nan)
has = ce_len > 0
first[has] = flat[offs[:-1][has]]
df["ce_n"] = ce_len
df["ce_first"] = first


def ce_bucket(row_n, v):
    if row_n == 0:
        return "unknown"
    if row_n > 1:
        return "multi(%d)" % min(row_n, 5)
    if np.isnan(v):
        return "nan"
    r = int(round(v))
    if r in (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100):
        return str(r)
    if r < 10:
        return "<10"
    if r < 20:
        return "10-19 other"
    if r < 40:
        return "20-39 other"
    if r < 60:
        return "40-59 other"
    return ">=60 other"


df["ce_bucket"] = [ce_bucket(a, b) for a, b in zip(df["ce_n"].values, df["ce_first"].values)]

res = {"rows": int(n), "identities_ik14": int(df["inchikey14"].nunique())}
res["by_source"] = {}
for src, g in df.groupby("ingest_lib"):
    d = {
        "spectra": int(len(g)),
        "identities": int(g["inchikey14"].nunique()),
        "instrument": g["instrument_type"].fillna("NA").value_counts().to_dict(),
        "polarity": g["ionization_mode"].fillna("NA").value_counts().to_dict(),
        "adduct_top": g["adduct"].fillna("NA").value_counts().head(8).to_dict(),
        "ce": g["ce_bucket"].value_counts().head(12).to_dict(),
        "spectra_per_identity_median": float(g.groupby("inchikey14").size().median()),
        "num_peaks_median": float(g["num_peaks"].median()),
    }
    res["by_source"][str(src)] = {k: ({str(kk): int(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                                  for k, v in d.items()}
res["instrument_x_polarity"] = {f"{a}|{b}": int(c) for (a, b), c in
                                df.groupby([df["instrument_type"].fillna("NA"),
                                            df["ionization_mode"].fillna("NA")]).size().items()}
res["ce_overall"] = {str(k): int(v) for k, v in df["ce_bucket"].value_counts().items()}
res["instrument_overall"] = {str(k): int(v) for k, v in df["instrument_type"].fillna("NA").value_counts().items()}
res["polarity_overall"] = {str(k): int(v) for k, v in df["ionization_mode"].fillna("NA").value_counts().items()}
# identities per instrument
res["identities_by_instrument"] = {str(k): int(v) for k, v in
                                   df.groupby(df["instrument_type"].fillna("NA"))["inchikey14"].nunique().items()}
# enveda subsets: identities with both polarities, multiple CE
for src in ("enveda-180", "enveda-np-examples"):
    g = df[df["ingest_lib"] == src]
    if len(g):
        per = g.groupby("inchikey14").agg(pols=("ionization_mode", "nunique"),
                                          ces=("ce_bucket", "nunique"),
                                          adds=("adduct", "nunique"),
                                          n=("adduct", "size"))
        res[f"{src}_per_identity"] = {
            "identities": int(len(per)),
            "both_polarities_share": float((per["pols"] > 1).mean()),
            "ce_levels_median": float(per["ces"].median()),
            "adducts_median": float(per["adds"].median()),
            "spectra_median": float(per["n"].median()),
            "spectra_max": int(per["n"].max()),
        }
res["seconds"] = round(time.time() - t0, 1)
with open(out, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
print("ok", res["seconds"], "s")

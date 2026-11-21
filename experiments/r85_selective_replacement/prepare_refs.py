"""Prepare the two disjoint reference populations and their anonymous spectral queries."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import CACHE, HERE, ROOT, bucket, save, sha
from conditions import energy_values, setting
from curate import allowed_smiles
from features import ADDUCTS


def main():
    refs, old_panel = allowed_smiles()
    source = pq.ParquetFile(ROOT / "data/train.parquet")
    train_sha = sha(ROOT / "data/train.parquet")
    assert train_sha == old_panel["train"]
    parts, offset = [], 0
    cols = ["ingest_lib","instrument_type","normalized_smiles","adduct","ionization_mode","collision_energy_ev",
            "collision_energy_orig","collision_energy_orig_units","num_peaks"]
    for i in range(source.num_row_groups):
        f = source.read_row_group(i, columns=cols).to_pandas()
        f["row"] = np.arange(offset, offset + len(f))
        offset += len(f)
        f = f[f.ingest_lib.eq("enveda-180") & f.instrument_type.eq("timsTOF") & f.adduct.isin(ADDUCTS) &
              f.normalized_smiles.isin(refs.index)].copy()
        if f.empty:
            continue
        # This library uses a small set of repeated acquisition settings.
        unique = {}
        for orig, unit, ev in f[["collision_energy_orig","collision_energy_orig_units","collision_energy_ev"]].itertuples(index=False, name=None):
            t = (orig, unit, tuple(ev) if ev is not None else ())
            if t not in unique:
                unique[t] = energy_values(ev, orig, unit)
        f["condition"] = [setting(a, e) if e else "" for a, orig, u, ev in
                          f[["adduct","collision_energy_orig","collision_energy_orig_units","collision_energy_ev"]].itertuples(index=False, name=None)
                          for e in [unique[(orig, u, tuple(ev) if ev is not None else ())]]]
        assert np.array_equal(f.ionization_mode, np.where(f.adduct.str.endswith("+"), "positive", "negative"))
        parts.append(f[["row","normalized_smiles","num_peaks","condition"]])
    frame = pd.concat(parts, ignore_index=True).join(refs, on="normalized_smiles", validate="many_to_one")
    sc = frame.scaffold_group.unique()
    cold_sc = {s for s in sc if bucket("R81R82|scaffold", int(s)) < 38}
    assert set(frame.scaffold_group).isdisjoint(pd.read_csv(ROOT / ".cache/r80_polarity/evaluation_only.csv",usecols=["scaffold"]).scaffold)
    warm = frame[~frame.scaffold_group.isin(cold_sc) & frame.num_peaks.ge(5) & frame.condition.ne("")].copy()
    warm = warm.sort_values(["num_peaks","row"],ascending=[False,True]).drop_duplicates(["metric_key","condition"])
    rng = np.random.default_rng(85016)
    sampled = []
    for name, block in warm.groupby("condition",sort=True):
        if len(block) >= 300:
            sampled.append(block.iloc[rng.choice(len(block), min(6000,len(block)), replace=False)])
    net = pd.concat(sampled).sort_values("row")
    conditions = sorted(net.condition.unique())
    netval = net.scaffold_group.map({s:bucket("R85|netval",int(s)) < 24 for s in net.scaffold_group.unique()})
    np.savez_compressed(CACHE / "net_plan.npz",row=net.row.to_numpy(np.int32), validation=netval.to_numpy(np.uint8),
                        cond=net.condition.map({c:i for i,c in enumerate(conditions)}).to_numpy(np.uint8), names=np.array(conditions))
    cold = frame[frame.scaffold_group.isin(cold_sc)]
    sets = [set(cold.loc[cold.condition.eq("[M+H]+|" + ev) & cold.num_peaks.ge(5),"metric_key"]) for ev in ("40","60")]
    chosen = sorted(set.intersection(*sets))
    chosen = set(np.random.default_rng(85017).choice(chosen, min(3600,len(chosen)), replace=False))
    cold = cold[cold.metric_key.isin(chosen)].copy()
    first = cold.sort_values("row").drop_duplicates("metric_key").copy()
    first["query"] = first.row.map(lambda n: f"R85_{int(n):07d}")
    first["split"] = first.scaffold_group.map(lambda s: bucket("R85|decision",int(s))).map(
        lambda n: "fit" if n < 150 else ("cal" if n < 201 else "test"))
    assert first.groupby("scaffold_group").split.nunique().eq(1).all() and set(net.scaffold_group).isdisjoint(first.scaffold_group)
    assert set(net.metric_key).isdisjoint(first.metric_key)
    truth = first.rename(columns={"metric_key":"key","scaffold_group":"scaffold"})[["query","key","scaffold","split"]]
    truth.to_csv(CACHE / "reference_truth.csv",index=False,lineterminator="\n")
    by_row = dict(zip(cold.row, cold.metric_key.map(first.set_index("metric_key")["query"])))
    schema = pq.read_schema(ROOT / "data/test.parquet").remove_metadata()
    obscols = [s for s in schema.names if s not in ("molecule_id","spectrum_id")]
    wanted = np.array(sorted(by_row))
    offset = 0
    out = CACHE / "reference_queries.parquet"
    with pq.ParquetWriter(out, schema, compression="zstd") as writer:
        for i in range(source.num_row_groups):
            n = source.metadata.row_group(i).num_rows
            lo, hi = wanted.searchsorted([offset,offset+n]); take = wanted[lo:hi]
            if len(take):
                a = source.read_row_group(i,columns=obscols).take(pa.array(take-offset))
                a = a.append_column("molecule_id", pa.array([by_row[int(r)] for r in take], type=pa.large_string()))
                a = a.append_column("spectrum_id", pa.array([f"S{int(r):09d}" for r in take],type=pa.large_string()))
                writer.write_table(a.select(schema.names).cast(schema))
            offset += n
    manifest = dict(protocol=sha(HERE/"PROTOCOL.txt"), train=train_sha, plan=sha(CACHE/"net_plan.npz"),
                    net_rows=len(net), net_molecules=int(net.metric_key.nunique()), settings=conditions,
                    net_validation_rows=int(netval.sum()), external_queries=len(truth), split=truth.split.value_counts().to_dict(),
                    external_scaffolds=int(truth.scaffold.nunique()), reference_queries=sha(out), reference_truth=sha(CACHE/"reference_truth.csv"))
    save(HERE/"references.json", manifest)
    print("red",len(net),"espectros",len(conditions),"condiciones; referencias",manifest["split"],flush=True)


if __name__=="__main__":
    main()

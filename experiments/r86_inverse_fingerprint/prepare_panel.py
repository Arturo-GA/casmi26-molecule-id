"""Curate anonymous queries on new scaffolds, independently of catalogue ranks and predictions."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from shared import CACHE85, EXP, RESULTS, ROOT, WORK, read, save, sha
from common import bucket
from curate import allowed_smiles
from features import ADDUCTS


def main():
    samples = [("enveda-np-examples", 250), ("enveda-180", 800)]
    refs, panel = allowed_smiles()
    excluded = set()
    for path in (CACHE85 / "reference_truth.csv", CACHE85 / "stress_truth.csv"):
        excluded.update(pd.read_csv(path, usecols=["scaffold"]).scaffold)
    cold = {s for s in refs.scaffold_group.unique()
            if s not in excluded and bucket("R81R82|scaffold", int(s)) < 38}
    refs = refs[refs.scaffold_group.isin(cold)]
    file = ROOT / "data/train.parquet"
    assert sha(file) == panel["train"]
    source = pq.ParquetFile(file)
    offset, parts = 0, []
    for group in range(source.num_row_groups):
        frame = source.read_row_group(group, columns=["normalized_smiles", "ingest_lib", "instrument_type", "adduct"]).to_pandas()
        frame["row"] = np.arange(offset, offset + len(frame))
        offset += len(frame)
        keep = (frame.instrument_type.eq("timsTOF") & frame.ingest_lib.isin(dict(samples))
                & frame.adduct.isin(ADDUCTS) & frame.normalized_smiles.isin(refs.index))
        if keep.any():
            parts.append(frame.loc[keep, ["normalized_smiles", "ingest_lib", "row"]])
    rows = pd.concat(parts, ignore_index=True).join(refs, on="normalized_smiles", validate="many_to_one")
    identities = rows.sort_values("row").drop_duplicates(["ingest_lib", "metric_key"])
    used = set()
    groups = []
    rng = np.random.default_rng(86014)
    for source_name, limit in samples:
        pool = identities[identities.ingest_lib.eq(source_name) & ~identities.scaffold_group.isin(used)].copy()
        # Uniform draw of scaffolds, then of identities within each chosen scaffold.
        by_scaffold = pool.iloc[rng.permutation(len(pool))].drop_duplicates("scaffold_group").sort_values("scaffold_group")
        chosen = by_scaffold.iloc[rng.permutation(len(by_scaffold))[:limit]].copy()
        chosen["query"] = [f"Q86_{i:04d}" for i in range(len(used), len(used) + len(chosen))]
        used.update(chosen.scaffold_group)
        groups.append(chosen)
    truth = pd.concat(groups).rename(columns={"scaffold_group": "scaffold", "metric_key": "key", "ingest_lib": "source"})
    assert truth.scaffold.is_unique and truth.key.is_unique and truth["query"].is_unique
    assert used.issubset(cold) and used.isdisjoint(excluded)
    sealed_truth = WORK / "fresh_truth.csv"
    truth[["query", "source", "scaffold", "key"]].to_csv(sealed_truth, index=False, lineterminator="\n")
    scans = rows.merge(truth[["query", "key", "source"]], left_on=["metric_key", "ingest_lib"],
                      right_on=["key", "source"], validate="many_to_one").sort_values("row")
    wanted = scans.row.to_numpy()
    owners = scans["query"].to_numpy()
    schema = pq.read_schema(ROOT / "data/test.parquet").remove_metadata()
    fields = [c for c in schema.names if c not in ("spectrum_id", "molecule_id")]
    path = WORK / "fresh_queries.parquet"
    offset = 0
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for group in range(source.num_row_groups):
            n = source.metadata.row_group(group).num_rows
            a, b = wanted.searchsorted([offset, offset+n])
            if b > a:
                raw = source.read_row_group(group, columns=fields).take(pa.array(wanted[a:b]-offset))
                raw = raw.append_column("molecule_id", pa.array(owners[a:b], type=pa.large_string()))
                raw = raw.append_column("spectrum_id", pa.array([f"S{n:09d}" for n in wanted[a:b]], type=pa.large_string()))
                writer.write_table(raw.select(schema.names).cast(schema))
            offset += n
    counts = {s: int((truth.source == s).sum()) for s, _ in samples}
    result = dict(queries=sha(path), truth=sha(sealed_truth), scaffolds=len(used), scans=len(scans), by_source=counts,
                  exclusions=["R80", "R85 reference", "R85 stress", "spectral training scaffolds"],
                  curator=sha(EXP / "prepare_panel.py"), protocol=sha(EXP / "PROTOCOL.txt"))
    save(RESULTS / "panel.json", result)
    print("Panel independiente", counts, len(scans), flush=True)


if __name__ == "__main__":
    main()

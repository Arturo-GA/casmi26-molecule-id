"""Draw a new random scaffold panel prior to looking at catalogue membership or predicted ranks."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from inputs import CACHE85, HERE, RESULTS, ROOT, WORK, WORK86, read, save, sha
from common import bucket
from curate import allowed_smiles
from features import ADDUCTS


def build():
    refs, origin = allowed_smiles()
    excluded = set()
    previous = (CACHE85/"reference_truth.csv",CACHE85/"stress_truth.csv",WORK86/"fresh_truth.csv")
    for file in previous:
        excluded.update(pd.read_csv(file,usecols=["scaffold"]).scaffold)
    cold = {s for s in refs.scaffold_group.unique() if s not in excluded and bucket("R81R82|scaffold",int(s))<38}
    refs = refs[refs.scaffold_group.isin(cold)]
    file = ROOT/"data/train.parquet"
    assert sha(file)==origin["train"]
    src = pq.ParquetFile(file)
    chunks,offset = [],0
    for g in range(src.num_row_groups):
        block = src.read_row_group(g,columns=["normalized_smiles","ingest_lib","instrument_type","adduct"]).to_pandas()
        block["row"] = np.arange(offset,offset+len(block))
        offset += len(block)
        keep = (block.instrument_type.eq("timsTOF")&block.ingest_lib.eq("enveda-180")&block.adduct.isin(ADDUCTS)
                &block.normalized_smiles.isin(refs.index))
        if keep.any():
            chunks.append(block.loc[keep,["row","normalized_smiles"]])
    rows = pd.concat(chunks,ignore_index=True).join(refs,on="normalized_smiles",validate="many_to_one")
    molecules = rows.sort_values("row").drop_duplicates("metric_key")
    rng = np.random.default_rng(87012)
    representatives = molecules.iloc[rng.permutation(len(molecules))].drop_duplicates("scaffold_group").sort_values("scaffold_group")
    picked = representatives.iloc[rng.permutation(len(representatives))[:1200]].copy().reset_index(drop=True)
    picked["query"] = [f"X87_{n:04d}" for n in range(len(picked))]
    truth = picked.rename(columns={"scaffold_group":"scaffold","metric_key":"key"})[["query","scaffold","key"]]
    assert truth.key.is_unique and truth.scaffold.is_unique and set(truth.scaffold).isdisjoint(excluded)
    truth.to_csv(WORK/"hold_truth.csv",index=False,lineterminator="\n")
    selected = rows.merge(truth[["query","key"]],left_on="metric_key",right_on="key",validate="many_to_one").sort_values("row")
    wanted = selected.row.to_numpy()
    owners = selected["query"].to_numpy()
    schema = pq.read_schema(ROOT/"data/test.parquet").remove_metadata()
    fields = [s for s in schema.names if s not in ("spectrum_id","molecule_id")]
    path = WORK/"hold_queries.parquet"
    offset = 0
    with pq.ParquetWriter(path,schema,compression="zstd") as writer:
        for g in range(src.num_row_groups):
            size = src.metadata.row_group(g).num_rows
            a,b = wanted.searchsorted([offset,offset+size])
            if b>a:
                raw = src.read_row_group(g,columns=fields).take(pa.array(wanted[a:b]-offset))
                raw = raw.append_column("molecule_id",pa.array(owners[a:b],type=pa.large_string()))
                raw = raw.append_column("spectrum_id",pa.array([f"S{i:09d}" for i in wanted[a:b]],type=pa.large_string()))
                writer.write_table(raw.select(schema.names).cast(schema))
            offset += size
    save(RESULTS/"panel.json",dict(queries=sha(path),truth=sha(WORK/"hold_truth.csv"),scaffolds=len(truth),scans=len(selected),
         eligible_scaffolds=len(representatives),source="enveda-180",seed=87012,protocol=sha(HERE/"PROTOCOL.txt"),
         exclusion_files=[sha(p) for p in previous],curator=sha(HERE/"panel.py")))
    print("Panel independiente",len(truth),len(selected),flush=True)


if __name__=="__main__":
    build()

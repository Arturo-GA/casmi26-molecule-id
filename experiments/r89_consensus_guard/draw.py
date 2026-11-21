"""Anonymous follow-up panel with no scaffold from the motivating result."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import CACHE85, EXP, PREV_WORK, RESULTS, ROOT, WORK, WORK86, save, sha
from common import bucket
from curate import allowed_smiles
from features import ADDUCTS


def draw():
    refs,pins = allowed_smiles()
    seen = set()
    for f in (CACHE85/"reference_truth.csv",CACHE85/"stress_truth.csv",WORK86/"fresh_truth.csv",PREV_WORK/"hold_truth.csv"):
        seen.update(pd.read_csv(f,usecols=["scaffold"]).scaffold)
    avail = {s for s in refs.scaffold_group.unique() if s not in seen and bucket("R81R82|scaffold",int(s))<38}
    refs = refs.loc[refs.scaffold_group.isin(avail)]
    src = pq.ParquetFile(ROOT/"data/train.parquet")
    assert sha(ROOT/"data/train.parquet")==pins["train"]
    parts,offset = [],0
    for g in range(src.num_row_groups):
        x = src.read_row_group(g,columns=["normalized_smiles","ingest_lib","adduct","instrument_type"]).to_pandas()
        x["row"] = np.arange(offset,offset+len(x)); offset += len(x)
        use = x.ingest_lib.eq("enveda-180")&x.instrument_type.eq("timsTOF")&x.adduct.isin(ADDUCTS)&x.normalized_smiles.isin(refs.index)
        if use.any():
            parts.append(x.loc[use,["row","normalized_smiles"]])
    scans = pd.concat(parts).join(refs,on="normalized_smiles",validate="many_to_one")
    mols = scans.sort_values("row").drop_duplicates("metric_key")
    rng = np.random.default_rng(89021)
    draw_order = mols.iloc[rng.permutation(len(mols))].drop_duplicates("scaffold_group").sort_values("scaffold_group")
    picked = draw_order.iloc[rng.permutation(len(draw_order))[:1600]].reset_index(drop=True)
    picked["query"] = [f"N89_{i:04d}" for i in range(len(picked))]
    answers = picked.rename(columns={"scaffold_group":"scaffold","metric_key":"key"})[["query","scaffold","key"]]
    assert answers.scaffold.is_unique and answers.key.is_unique and seen.isdisjoint(answers.scaffold)
    answers.to_csv(WORK/"answers.csv",index=False,lineterminator="\n")
    wanted = scans.merge(answers,left_on="metric_key",right_on="key",validate="many_to_one").sort_values("row")
    ids,owners = wanted.row.to_numpy(),wanted["query"].to_numpy()
    schema = pq.read_schema(ROOT/"data/test.parquet").remove_metadata()
    cols = [k for k in schema.names if k not in ("spectrum_id","molecule_id")]
    out = WORK/"queries.parquet"
    offset = 0
    with pq.ParquetWriter(out,schema,compression="zstd") as writer:
        for g in range(src.num_row_groups):
            n = src.metadata.row_group(g).num_rows
            a,b = ids.searchsorted([offset,offset+n])
            if b>a:
                obs = src.read_row_group(g,columns=cols).take(pa.array(ids[a:b]-offset))
                obs = obs.append_column("molecule_id",pa.array(owners[a:b],type=pa.large_string()))
                obs = obs.append_column("spectrum_id",pa.array([f"S{i:09d}" for i in ids[a:b]],type=pa.large_string()))
                writer.write_table(obs.select(schema.names).cast(schema))
            offset += n
    save(RESULTS/"panel.json",dict(n=len(answers),eligible=len(draw_order),scans=len(ids),queries=sha(out),
         truth=sha(WORK/"answers.csv"),protocol=sha(EXP/"PROTOCOL.txt"),curator=sha(EXP/"draw.py")))
    print("Panel R89",len(answers),len(ids),flush=True)


if __name__=="__main__":
    draw()

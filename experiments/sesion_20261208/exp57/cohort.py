"""Select a deterministic forward-calibration cohort from the official training data."""
from hashlib import blake2b, file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TRAIN=Path("C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data/train.parquet")
BANK=ROOT/"exp01/data/ice"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def order(key):
    return blake2b(("57:"+key).encode(),digest_size=8).digest()


def run():
    pqf=pq.ParquetFile(TRAIN)
    columns=["ingest_lib","inchikey14","normalized_smiles","adduct","instrument_type","collision_energy_ev"]
    selected=[]
    pos=0
    for batch in pqf.iter_batches(batch_size=32000,columns=columns):
        d=batch.to_pandas()
        d.index+=pos
        pos+=len(d)
        d=d[d.ingest_lib.isin(["enveda-180","enveda-np-examples"]) & d.adduct.eq("[M+H]+") & d.inchikey14.notna() & d.normalized_smiles.notna()]
        selected.append(d)
    d=pd.concat(selected)
    picked=[]
    groups={}
    for lib,g in d.groupby("ingest_lib"):
        ids=sorted(g.inchikey14.unique(),key=order)
        if lib=="enveda-180":
            ids=ids[:1200]
        groups[lib]={"eligible":g.inchikey14.nunique(),"selected":len(ids)}
        keep=g[g.inchikey14.isin(ids)].copy()
        keep["energy"]=keep.collision_energy_ev.map(lambda v: float(np.median(v)) if isinstance(v,(list,np.ndarray)) and len(v) else np.nan)
        for _,part in keep.groupby("inchikey14"):
            seq=part.sort_values("energy",kind="stable").index.to_numpy()
            picked.extend(seq[np.unique(np.round((len(seq)-1)*np.array([.25,.75])).astype(int))].tolist())
    lookup=d.loc[picked].copy()
    lookup["energy"]=lookup.collision_energy_ev.map(lambda v: float(np.median(v)) if isinstance(v,(list,np.ndarray)) and len(v) else np.nan)
    assert lookup.index.is_unique
    wanted=set(picked)
    cols=["ms2_mzs","ms2_normalized_intensities","precursor_mz"]
    measured=[]
    pos=0
    for gi in range(pqf.num_row_groups):
        size=pqf.metadata.row_group(gi).num_rows
        indices=sorted(i for i in wanted if pos<=i<pos+size)
        if indices:
            table=pqf.read_row_group(gi,columns=cols).take(np.array(indices)-pos).to_pandas()
            table.index=indices
            measured.append(table)
        pos+=size
    out=lookup.join(pd.concat(measured),validate="one_to_one").sort_index()
    path=HERE/"training_spectra.parquet"
    out.to_parquet(path,index=True)
    (HERE/"cohort.json").write_text(json.dumps({"groups":groups,"spectra":len(out),"training_source":str(TRAIN),
        "selection":digest(path),"code":digest(Path(__file__)),
        "protocol":digest(HERE/"PROTOCOL.md")},indent=2,default=int),encoding="utf8")
    print(groups,len(out),flush=True)


if __name__=="__main__":
    run()

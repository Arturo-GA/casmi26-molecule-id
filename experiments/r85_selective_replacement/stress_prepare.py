"""Select an independent, rank-stratified stress sample without consulting the learned decisions."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import CACHE,HERE,ROOT,bucket,read,save,sha
from compare import ADDUCT_MASS,load_catalog
from curate import allowed_smiles
from features import ADDUCTS


def main():
    refs,_=allowed_smiles()
    prior=pd.read_csv(CACHE/"reference_truth.csv",usecols=["scaffold"])
    prior_sc=set(prior.scaffold)
    allowed={s for s in refs.scaffold_group.unique() if bucket("R81R82|scaffold",int(s))<38 and s not in prior_sc}
    refs=refs[refs.scaffold_group.isin(allowed)]
    src=pq.ParquetFile(ROOT/"data/train.parquet")
    parts=[];offset=0
    cols=["normalized_smiles","ingest_lib","instrument_type","adduct","precursor_mz","num_peaks","collision_energy_ev","collision_energy_orig_units"]
    for rg in range(src.num_row_groups):
        f=src.read_row_group(rg,columns=cols).to_pandas()
        f["row"]=np.arange(offset,offset+len(f));offset+=len(f)
        f=f[f.normalized_smiles.isin(refs.index)&f.ingest_lib.eq("enveda-180")&f.instrument_type.eq("timsTOF")&f.adduct.isin(ADDUCTS)].copy()
        if len(f):
            f["ev"]=[abs(e[0]) if e is not None and len(e)==1 and u=="eV" and a=="[M+H]+" else -1
                     for e,u,a in f[["collision_energy_ev","collision_energy_orig_units","adduct"]].itertuples(index=False,name=None)]
            parts.append(f[["normalized_smiles","row","precursor_mz","num_peaks","ev"]])
    frame=pd.concat(parts,ignore_index=True).join(refs,on="normalized_smiles")
    by=frame[frame.ev.isin([40,60])&frame.num_peaks.ge(5)].sort_values(["num_peaks","row"],ascending=[False,True]).drop_duplicates(["metric_key","ev"])
    piv=by.pivot(index="metric_key",columns="ev",values="precursor_mz").dropna()
    piv=piv[(piv[40]-piv[60]).abs()<=np.maximum(.003,piv[40]*15.e-6)]
    masses=piv.mean(axis=1)-ADDUCT_MASS["[M+H]+"]
    key_sc=frame.drop_duplicates("metric_key").set_index("metric_key").scaffold_group.to_dict()
    catalog,blocked=load_catalog()
    from audit import identities
    _,lookup=identities()
    mass=catalog.mass.to_numpy();pop=catalog["pop"].to_numpy();smiles=catalog.smiles.to_numpy();pid=catalog.pid.to_numpy()
    selected={};used=set();strata={"1-10":0,"11-25":0,"26-256":0};window_cache={}
    for key in np.random.default_rng(85137).permutation(masses.index):
        sc=int(key_sc[key])
        if sc in used:continue
        m=masses[key];lo=mass.searchsorted(m*(1.-1.e-5));hi=mass.searchsorted(m*(1.+1.e-5),side="right")
        if (lo,hi) not in window_cache:
            idx=np.arange(lo,hi);idx=idx[np.lexsort((pid[idx],-pop[idx]))]
            positions={};seen=set(blocked)
            for i in idx:
                ident=lookup(smiles[i])
                if ident and ident not in seen:
                    positions[ident]=len(positions)+1;seen.add(ident)
                    if len(positions)==256:break
            window_cache[(lo,hi)]=positions
        r=window_cache[(lo,hi)].get(key,0)
        if not r:continue
        name="1-10" if r<=10 else ("11-25" if r<=25 else "26-256")
        if strata[name]>=500:continue
        strata[name]+=1;used.add(sc);selected[key]=(name,sc,r)
        if min(strata.values())==500:break
    assert used.isdisjoint(prior_sc) and len(used)==len(selected)
    sub=frame[frame.metric_key.isin(selected)]
    first=sub.groupby("metric_key").row.min().to_dict()
    anon={k:f"X85_{first[k]:07d}" for k in selected}
    truth=pd.DataFrame([dict(query=anon[k],key=k,scaffold=sc,sampling_stratum=g,selection_rank=r,source="enveda-180")
                       for k,(g,sc,r) in selected.items()])
    truth.to_csv(CACHE/"stress_truth.csv",index=False,lineterminator="\n")
    byrow=dict(zip(sub.row,sub.metric_key.map(anon)))
    ids=np.array(sorted(byrow));offset=0
    schema=pq.read_schema(ROOT/"data/test.parquet").remove_metadata();cols=[c for c in schema.names if c not in ("spectrum_id","molecule_id")]
    path=CACHE/"stress_queries.parquet"
    with pq.ParquetWriter(path,schema,compression="zstd") as writer:
        for group in range(src.num_row_groups):
            n=src.metadata.row_group(group).num_rows;a,b=ids.searchsorted([offset,offset+n]);take=ids[a:b]
            if len(take):
                obs=src.read_row_group(group,columns=cols).take(pa.array(take-offset))
                obs=obs.append_column("molecule_id",pa.array([byrow[int(i)] for i in take],type=pa.large_string()))
                obs=obs.append_column("spectrum_id",pa.array([f"S{int(i):09d}" for i in take],type=pa.large_string()))
                writer.write_table(obs.select(schema.names).cast(schema))
            offset+=n
    save(HERE/"stress_panel.json",dict(strata=strata,scaffolds=len(used),queries=sha(path),truth=sha(CACHE/"stress_truth.csv"),
        protocol=sha(HERE/"ESTRES.txt"),model_lock=sha(HERE/"model_lock.json")))
    print(strata,len(truth),flush=True)


if __name__=="__main__":
    main()

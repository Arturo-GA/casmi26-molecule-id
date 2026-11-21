"""Select new chemical scaffolds and anonymous spectra without a spectral search."""
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from common import EXP,HERE,LOOKUP,MB,RESULTS,ROOT,STRUCT,TRAIN,WORK,digest,encode,massbank_rows,read,save,sha

sys.path.insert(0,str(EXP/"r80_v589_polarity"))
from prepare import closure


def history():
    files=[ROOT/f".cache/{s}" for s in ("r80_polarity/evaluation_only.csv","r85_selective/reference_truth.csv",
           "r85_selective/stress_truth.csv","r86_inverse/fresh_truth.csv","r87_r88/hold_truth.csv","r89_consensus/answers.csv")]
    files += [EXP/f"r90_r91_v589_transfer/results/{s}_prior_por_consulta.csv" for s in ("r74","r78")]
    rows=pd.concat([pd.read_csv(f,usecols=["key","scaffold"]) for f in files])
    return set(rows.key),set(rows.scaffold),{f.name+":"+f.parent.name:sha(f) for f in files}


def candidate_scans(refs):
    lookup=refs.set_index("normalized_smiles")[["metric_key","scaffold_group","formula","inchikey14"]]
    src=pq.ParquetFile(TRAIN)
    scans=[]
    off=0
    cols=["ingest_lib","normalized_smiles","adduct","ionization_mode","instrument_type","collision_energy_ev",
          "collision_energy_orig_units","num_peaks","precursor_mz"]
    for i in range(src.num_row_groups):
        tab=src.read_row_group(i,columns=cols,use_threads=False).to_pandas()
        tab["row"]=np.arange(off,off+len(tab))
        off+=len(tab)
        tof=tab.instrument_type.fillna("").str.contains("tof|time.of.flight",case=False,regex=True)
        good=tof&tab.ingest_lib.isin(["enveda-180","riken"])&tab.normalized_smiles.isin(lookup.index)
        good&=((tab.adduct.eq("[M+H]+")&tab.ionization_mode.eq("positive"))|(tab.adduct.eq("[M-H]-")&tab.ionization_mode.eq("negative")))
        good&=tab.num_peaks.ge(4)&tab.precursor_mz.gt(0)
        part=tab.loc[good].copy()
        if len(part):
            part["condition"]=[f"{a}|{u}|{tuple(e) if e is not None else ()}" for a,u,e in
                               zip(part.adduct,part.collision_energy_orig_units,part.collision_energy_ev)]
            scans.append(part.drop(columns=["collision_energy_ev"]).join(lookup,on="normalized_smiles"))
    return pd.concat(scans,ignore_index=True)


def choose(candidates,used,tag,source,stratum,limit):
    c=candidates[(candidates.ingest_lib==source)&(~candidates.scaffold_group.isin(used))]
    if stratum!="unselected":
        c=c[c.stratum.eq(stratum)]
    c=c.assign(draw=[encode(tag,k) for k in c.metric_key]).sort_values("draw")
    c=c.drop_duplicates("scaffold_group").head(limit).copy()
    used.update(c.scaffold_group)
    c["design"]=stratum
    return c


def main():
    old,scaffolds,history_files=history()
    ref=pd.read_parquet(LOOKUP).merge(pd.read_parquet(STRUCT,columns=["smiles","scaffold_group","formula","inchikey14"]),
                                      left_on="normalized_smiles",right_on="smiles",validate="one_to_one")
    blocked=closure(ref,set(ref.loc[ref.scaffold_group.isin(scaffolds),"metric_key"].dropna())|old)
    available=ref[ref.metric_key.notna()&ref.group_token.notna()&ref.scaffold_group.ge(0)&
                  ~ref.group_token.isin(blocked.group_token)&~ref.inchikey14.isin(blocked.inchikey14)&
                  ~ref.metric_key.isin(blocked.metric_key)].copy()
    for field in ("group_token","metric_key","inchikey14"):
        available=available[available.groupby(field).scaffold_group.transform("nunique").eq(1)]
    refs=massbank_rows()
    raw=ref.dropna(subset=["metric_key"]).groupby("inchikey14").metric_key.agg(["first","nunique"])
    raw=raw.loc[raw["nunique"].eq(1),"first"]
    refs["key"]=refs.raw.map(raw)
    refs["identity"]=refs.key.fillna(refs.raw)
    eligible=set(refs.key.dropna())
    formulas=refs.dropna(subset=["identity"]).groupby("formula").identity.nunique()
    scans=candidate_scans(available)
    cand=scans.sort_values(["ingest_lib","row"]).drop_duplicates(["ingest_lib","metric_key"]).copy()
    exact=cand.metric_key.isin(eligible)
    count=cand.formula.map(formulas).fillna(0)
    cand["stratum"]=np.select([exact&(count>1),exact,count>0],["both","exact","isomer"],default="neither")
    counts=cand.groupby(["ingest_lib","stratum"]).scaffold_group.nunique().to_dict()
    print("Esqueletos disponibles",counts,flush=True)
    spans=[("riken","both",64),("riken","exact",16),("riken","isomer",32),("enveda-180","both",8),
           ("enveda-180","isomer",16),("enveda-180","unselected",8)]
    used=set()
    pieces=[]
    for src,stratum,n in spans:
        sel=choose(cand,used,"reserve",src,stratum,n)
        if src=="enveda-180" and stratum=="both" and len(sel)<n:
            sel=pd.concat([sel,choose(cand,used,"reserve",src,"exact",n-len(sel))])
        pieces.append(sel)
    reserve=pd.concat(pieces).assign(split="reserve")
    cal=[("riken","both",950),("riken","exact",650),("riken","isomer",750),("enveda-180","isomer",500),("enveda-180","unselected",150)]
    dev=pd.concat([choose(cand,used,"development",s,k,n) for s,k,n in cal]).assign(split="development")
    panel=pd.concat([reserve,dev])
    assert panel.scaffold_group.is_unique and panel.metric_key.is_unique and not set(panel.scaffold_group)&scaffolds
    answers=panel[["metric_key","scaffold_group","ingest_lib","split","design","stratum","formula"]].rename(columns={
        "metric_key":"key","scaffold_group":"scaffold","ingest_lib":"source"})
    answers["query"]=["R94_"+encode("query",r)[:16] for r in panel.row]
    answers=answers.set_index("query").sort_index()
    answers.to_csv(WORK/"truth.csv",lineterminator="\n")
    selected=scans.merge(answers.reset_index()[["query","key","source"]],left_on=["metric_key","ingest_lib"],right_on=["key","source"])
    selected["take_order"]=[encode("acquisition",r) for r in selected.row]
    selected=selected.sort_values("take_order")
    selected["replicate"]=selected.groupby(["query","condition"]).cumcount()
    selected=selected.sort_values(["replicate","take_order"]).groupby("query",sort=False).head(6).sort_values(["query","row"])
    rows={q:g.row.tolist() for q,g in selected.groupby("query")}
    schema=pq.read_schema(ROOT/"data/test.parquet").remove_metadata()
    cols=[x for x in schema.names if x not in ("molecule_id","spectrum_id")]
    indices={r:(q,i) for q,rr in rows.items() for i,r in enumerate(rr)}
    ix=np.array(sorted(indices),dtype=int)
    src=pq.ParquetFile(TRAIN)
    data=[]
    offset=0
    for i in range(src.num_row_groups):
        n=src.metadata.row_group(i).num_rows
        a,b=ix.searchsorted([offset,offset+n])
        if b>a:
            part=src.read_row_group(i,columns=cols).take(pa.array(ix[a:b]-offset)).to_pylist()
            for k,v in zip(ix[a:b],part):
                q,j=indices[k]
                data.append(dict(molecule_id=q,spectrum_id=f"{q}_{j:04d}",**v))
        offset+=n
    data.sort(key=lambda r:(r["molecule_id"],r["spectrum_id"]))
    pq.write_table(pa.Table.from_pylist(data,schema=schema),WORK/"queries.parquet",compression="zstd")
    test=set(answers.index[answers.split.eq("reserve")])
    test_data=[row for row in data if row["molecule_id"] in test]
    testkeys=set(answers.loc[sorted(test),"key"])
    hidden=closure(ref,testkeys)
    catalog=pd.read_parquet(EXP/"r35_open_retrieval/catalogue/representations.parquet",columns=["source","key"])
    known=set(catalog.loc[catalog.source.astype(int).map(lambda x:bool(x&2)),"key"])|eligible
    unsupported=closure(ref,testkeys-known)
    def mask(frame):
        return {field:sorted(set(frame[col].dropna())) for field,col in
                [("groups","group_token"),("keys","metric_key"),("raw","inchikey14"),("smiles","normalized_smiles")]}
    save(WORK/"mask.json",dict(spectra=mask(hidden),train_only=mask(unsupported)))
    save(WORK/"reserve_indices.json",{q:rows[q] for q in sorted(test)})
    manifest=dict(reserve=len(test),development=len(dev),scans=len(data),reserve_scans=len(test_data),
                  observed=digest(test_data),protocol=sha(HERE/"PROTOCOL.txt"),queries=sha(WORK/"queries.parquet"),
                  truth=sha(WORK/"truth.csv"),indices=sha(WORK/"reserve_indices.json"),mask=sha(WORK/"mask.json"),
                  source_train=sha(TRAIN),massbank=sha(MB),history=history_files,groups=len(set(hidden.group_token)),
                  unaccredited=len(testkeys-known),design=answers.groupby(["split","source","design"]).size().rename("n").reset_index().to_dict("records"))
    save(RESULTS/"panel.json",manifest)
    print("Panel sellado",manifest["reserve"],manifest["development"],manifest["reserve_scans"],flush=True)


if __name__=="__main__":
    main()

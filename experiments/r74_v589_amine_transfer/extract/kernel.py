"""Private CPU extraction of only the data needed for the 40-query V589 replay."""
import hashlib
import json
import os
import shutil
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","ARROW_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")


def locate(slug,name):
    found=[p for p in INPUT.rglob(name) if slug in p.parts]
    assert found,(slug,name)
    return min(found,key=lambda p:(len(p.parts),str(p)))


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    cached=locate("casmi26-r69-full-control","r68_complete.json").parent
    payload=locate("casmi26-r69-paired-consumer-inputs","queries.parquet").parent
    completed=json.loads((cached/"r68_complete.json").read_text())
    assert completed["arm"]=="baseline_observer" and completed["queries"]==40
    for name in ["frozen_candidate_evidence.parquet","neural_candidate_features.parquet"]:
        assert sha(cached/name)==completed["files"][name]
    assert sha(cached/"frozen_candidate_evidence.parquet")=="bcfaabcdbe9471b71839b2b4bfb5c4e4ab117b6cec8ea6016262e4f956940031"
    queries=pd.read_parquet(payload/"queries.parquet")
    assert len(queries)==137 and queries.molecule_id.nunique()==40
    q=queries.precursor_mz.to_numpy(dtype=float)
    def precursor_slice(x):
        mask=np.zeros(len(x),bool)
        for prec in q:mask|=np.abs(x-prec)<=prec*1e-5+.0020001
        return mask
    required=["effective_query_spectra.parquet","e004_candidate_inputs.json","neural_public.parquet"]
    for name in required: shutil.copyfile(cached/name,OUT/name)
    # The two actual checkpoint identities are written without importing any public model code.
    vm=locate("casmi26-scorer-train-v80","final_model.pt")
    pub=locate("casmi-spectrum-model-v1","final_model.pt")
    for name in ["final_model.pt","config_used.json"]:shutil.copyfile(vm.parent/name,OUT/("v80_"+name))
    ev=pd.read_parquet(cached/"frozen_candidate_evidence.parquet")
    ids=set(ev.metric_key.astype(str))
    if (cached/"outsider_evidence.parquet").is_file():
        ext=pd.read_parquet(cached/"outsider_evidence.parquet")
        if "metric_key" in ext:ids.update(ext.metric_key.astype(str))
    pop=pd.read_csv(locate("casmi26-pubchem-popularity-prior","pool_popularity.csv"))
    pop[pop.inchikey14.isin(ids)].to_csv(OUT/"pool_popularity.csv",index=False)
    lot=list(INPUT.rglob("candidates_lotus.parquet"))
    if lot:
        lt=pd.read_parquet(lot[0],columns=["smiles","monoisotopic_mass"])
        eff=pd.read_parquet(cached/"effective_query_spectra.parquet",columns=["nm"])
        masses=lt.monoisotopic_mass.to_numpy(dtype=float);keep=np.zeros(len(lt),bool)
        for m in eff.nm.dropna().unique():keep|=np.abs(masses-m)<=m*15e-6+1e-8
        lt[keep].to_parquet(OUT/"candidates_lotus.parquet",index=False)
    hm=locate("casmi26-extlib","ext_meta.parquet")
    h=pd.read_parquet(hm)
    em=hm.parent/"ext_mass.parquet"
    if em.is_file():
        z=pd.read_parquet(em)
        if "exact_mass" in z.columns:h["exact_mass"]=z.exact_mass.values
    keep=precursor_slice(h.precursor_mz.astype(float).to_numpy())
    if "exact_mass" in h:keep &= (h.exact_mass>0).to_numpy()
    hs=h[keep].copy()
    for name in ["ext_mz.npy","ext_in.npy"]:
        a=np.load(hm.parent/name,mmap_mode="r")
        np.save(OUT/name,np.asarray(a[hs.index.to_numpy()]))
    hs.reset_index(drop=True).to_parquet(OUT/"ext_meta.parquet")
    if "exact_mass" in hs: hs[["exact_mass"]].reset_index(drop=True).to_parquet(OUT/"ext_mass.parquet")
    mp=locate("casmi-2026-spectral-library-massbankharmonized","spectra.parquet")
    mb=pd.read_parquet(mp,columns=["smiles","exact_mass","ion_mode","mzs","intensities","is_casmi_subset"])
    mode=np.where(mb.ion_mode.astype(str).str.lower().str.contains("pos"),1,-1)
    mi=precursor_slice(mb.exact_mass.astype(float).to_numpy()+1.007276*mode)&~mb.is_casmi_subset.astype(bool).to_numpy()
    mb[mi].to_parquet(OUT/"massbank_spectra.parquet",index=False)
    audit=dict(queries=40,query_sha=sha(payload/"queries.parquet"),r69_evidence=sha(cached/"frozen_candidate_evidence.parquet"),
        public_sha=sha(pub),v80_sha=sha(vm),v80_config=sha(vm.parent/"config_used.json"),
        pop_source_rows=len(pop),pop_selected=int(pop.inchikey14.isin(ids).sum()),lotus=bool(lot),
        hata_total=len(h),hata_slice=len(hs),hata_columns=list(hs),massbank_total=len(mb),massbank_slice=int(mi.sum()),
        files={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and not p.name.startswith(".")})
    (OUT/"r74_extract.json").write_text(json.dumps(audit,indent=2))
    print("R74 extraction OK",len(hs),int(mi.sum()))


if __name__=="__main__":main()

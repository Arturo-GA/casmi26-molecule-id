"""Reconstruct the signed reviews and score auxiliary columns without loading panel answers."""
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R71=HERE.parent/"r71_chemical_case_review"
R74=HERE.parent/"r74_v589_amine_transfer/run"
R75=HERE.parent/"r75_v589_amine_tail/output"
sys.path.insert(0,str(HERE.parent/"r72_fixed_isomers"))
from common import digest, read, put, sha, utc, PROTON
from rank import matches,fragment_masses,H
from metric_key import metric_key
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as desc
import numpy as np
import pandas as pd

O=HERE/"run";O.mkdir(exist_ok=True)
key=lru_cache(None)(metric_key)
AUTH="411373ca482a08bbb32edaf782ec050000098e35fa768d5a06ffa8b300c5ef46"


def old_choices():
    spec=importlib.util.spec_from_file_location("r71_seal",R71/"evaluation/evaluate.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    _,reviews,_=mod.verify_freeze(R71/"FREEZE.json",AUTH)
    return {k:[(c["official_key"],c["smiles"]) for c in v["choices"]] for k,v in reviews.items()}


@lru_cache(None)
def properties(smiles):
    m=Chem.MolFromSmiles(smiles)
    z=Chem.GetFormalCharge(m)
    mass=desc.CalcExactMolWt(m)
    return (mass+PROTON if z==0 else mass if z==1 else None),m.GetNumBonds()


@lru_cache(None)
def ion_masses(s,b):
    masses=fragment_masses(s,max_breaks=b,max_bonds=128)
    return np.unique(np.round(np.concatenate([masses+PROTON+d*H for d in (-2,-1,0,1,2)]),7))


def spec_features(row):
    mz=np.asarray(row.ms2_mzs);inten=np.asarray(row.ms2_normalized_intensities)
    assert row.adduct=="[M+H]+" and row.ionization_mode=="positive" and row.collision_energy_orig_units=="eV"
    ce=float(row.collision_energy_ev[0])
    assert len(row.collision_energy_ev)==1 and float(row.collision_energy_orig)==ce
    assert np.isfinite(inten).all() and np.isfinite(mz).all() and row.base_peak_intensity>0
    eligible=np.flatnonzero((mz>=20)&(mz<=row.precursor_mz-2)&(inten>=.01*inten.max())&(inten>0))
    ix=eligible[np.argsort(-inten[eligible],kind="stable")[:60]]
    return ce,float(row.base_peak_intensity),mz[ix],np.sqrt(inten[ix]/inten.max())


def trajectory(views):
    # Match the same product across the lowest and highest energy. Percent of that spectrum's base peak.
    a,b=views[0],views[-1]
    if a[0]==b[0]:return None
    _,_,x,iw=a;_,_,y,jw=b
    vals=[]
    for mz in np.unique(np.concatenate([x,y])):
        tol=max(.005,mz*1e-5)
        lo=float(np.max(iw[np.abs(x-mz)<=tol],initial=0)**2)
        hi=float(np.max(jw[np.abs(y-mz)<=tol],initial=0)**2)
        vals.append((abs(hi-lo),float(mz),lo,hi))
    _,mz,lo,hi=max(vals)
    return dict(mz=mz,low=lo,high=hi,ev_low=a[0],ev_high=b[0],base_low=a[1],base_high=b[1])


def rank_pool(candidates,views,prec,base,group,mid):
    tie=sorted(candidates,key=lambda k:(base.index(k) if k in base else len(base),digest("R76-tie"+k)))
    ppm={k:(abs(properties(candidates[k])[0]/prec-1)*1e6 if properties(candidates[k])[0] else 1e9) for k in tie}
    live=[k for k in tie if ppm[k]<=10]
    rest=[k for k in tie if k not in live]
    if not live:
        return dict(orders={name:tie for name in ("mass","ms2","energy","bpi","protected")},perm=[tie]*200,n_mass=0)
    one=[];two=[]
    for _,_,mz,w in views:
        hs=[]
        for cuts in (1,2):
            rows=[]
            for k in live:
                ions=ion_masses(candidates[k],cuts)
                rows.append(matches(mz,ions) if len(ions)>1 else np.zeros(len(mz),bool))
            hs.append(np.asarray(rows,dtype=float))
        common_weight=np.log((1+len(live))/(1+hs[1].sum(0)))
        # Same IDF in both cut arms so changing energy does not itself change peak rarity.
        one.append(hs[0]@(w*common_weight)/max(w.sum(),1e-10))
        two.append(hs[1]@(w*common_weight)/max(w.sum(),1e-10))
    one=np.array(one);two=np.array(two)
    e=np.array([v[0] for v in views]);t=(e-e.min())/max(1.,e.max()-e.min())
    quality=np.sqrt([v[1] for v in views]);quality/=quality.sum()
    def order(s):
        return [live[i] for i in np.argsort(-np.round(s,10),kind="stable")]+rest
    def combine(ce):
        return one+(two-one)*ce[:,None]
    mass=sorted(live,key=lambda k:round(ppm[k],5))+rest
    full=order(quality@combine(t))
    orders=dict(mass=mass,ms2=order(two.mean(0)),energy=order(combine(t).mean(0)),bpi=full,
                protected=base if group else full)
    rng=np.random.default_rng(int(digest("R76-shuffle"+mid)[:16],16))
    perm=[order(quality@combine(rng.permutation(t))) for _ in range(200)]
    return dict(orders=orders,perm=perm,n_mass=len(live))


def main():
    teacher=old_choices()
    mp=read(R71/"curator_private/CASE_MAPPING_DO_NOT_OPEN.json")
    ids={v["r69_query_id"]:v["case_id"] for v in mp["cases"]}
    q=pd.read_parquet(R74/"input/mass-spectra/test.parquet")
    base=pd.read_csv(R74/"submission.csv",dtype=str);lib=pd.read_parquet(R74/"frozen_candidate_evidence.parquet").groupby("molecule_id").library_max.max()
    gen=pd.read_parquet(R75/"evidence.parquet")
    pred={};vitals={}
    shuffles={};candidate_counts={}
    for mid,joined in base.itertuples(index=False):
        case=ids[mid]
        raw=q[q.molecule_id==mid]
        views=sorted([spec_features(row) for row in raw.itertuples()],key=lambda v:v[0])
        prec=float(raw.precursor_mz.median())
        original={key(s):s for s in joined.split(";")}
        extended={**original,**{v.metric_key:v.smiles for v in gen[gen.molecule_id==mid].itertuples()},**dict(teacher[case])}
        protect=lib[mid]>=.9
        pred[case]={"V589":list(original),"R71":[k for k,_ in teacher[case]],"mid":mid}
        vitals[case]=dict(energy=[v[0] for v in views],base_intensity=[v[1] for v in views],precursor=prec,range_prec_ppm=float(1e6*(raw.precursor_mz.max()-raw.precursor_mz.min())/prec),
                         count_raw=[len(row.ms2_mzs) for row in raw.sort_values("precursor_mz").itertuples()],change=trajectory(views),protected=bool(protect))
        for tag,cand in [("base",original),("expanded",extended)]:
            result=rank_pool(cand,views,prec,list(original),protect,mid)
            for name,order in result["orders"].items():pred[case][tag+"_"+name]=order[:25]
            # Store shuffled ranks as indices to avoid repeating chemical keys.
            table=list(cand);ix={k:i for i,k in enumerate(table)}
            shuffles[case+"_"+tag]=dict(keys=table,ranks=[[ix[k] for k in row[:25]] for row in result["perm"]])
            candidate_counts[case+"_"+tag]=[len(cand),result["n_mass"]]
    put(O/"locked_predictions.json",pred);put(O/"shuffles.json",shuffles);put(O/"vitals.json",vitals);put(O/"catalog_counts.json",candidate_counts)
    inputs=[R71/"FREEZE.json",R74/"submission.csv",R74/"input/mass-spectra/test.parquet",R75/"evidence.parquet",HERE/"PROTOCOL.txt",Path(__file__)]
    put(O/"lock.json",dict(utc=utc(),inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},outputs={p.name:sha(p) for p in O.glob("*.json")}))
    print("Locked",len(pred),"molecules, two catalogs, 200 energy permutations each.")


if __name__=="__main__":main()

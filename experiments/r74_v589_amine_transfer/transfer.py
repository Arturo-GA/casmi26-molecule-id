"""Apply frozen R73 scoring to candidates of a genuine ranking without opening the answer ledger."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"r73_amine_analogs"))
from shared import *
from spectra import fetch,pick_query,arrays,cosine,duplicate
from rank_analogs import conditions
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg
from collections import defaultdict,Counter
from functools import lru_cache
LOCAL=Path(__file__).resolve().parent
W=LOCAL/"run"
key=lru_cache(None)(metric_key)
ctl=read(W/"control_lock.json")
assert sha(W/"submission.csv")==ctl["sha256"]
qtab=pd.read_parquet(W/"input/mass-spectra/test.parquet")
base=pd.read_csv(W/"submission.csv",dtype=str,keep_default_na=False)
ev=pd.read_parquet(W/"frozen_candidate_evidence.parquet").groupby("molecule_id").library_max.max().to_dict()
reasons={};jobs=[];affected_rows={}


def measurements(frame):
    rr={}
    for r in frame.itertuples():
        if r.adduct!="[M+H]+" or r.ionization_mode!="positive":continue
        raw=[(float(m),float(v)) for m,v in zip(r.ms2_mzs,r.ms2_normalized_intensities) if m>0 and v>0 and np.isfinite(m+v)]
        if not raw:continue
        mx=max(v for _,v in raw)
        peaks=sorted(sorted([(m,v/mx) for m,v in raw if 20<=m<=r.precursor_mz-2 and v>=.01*mx],key=lambda v:(-v[1],v[0]))[:40])
        if not peaks:continue
        fp=digest(repr(sorted((round(m,3),round(v/mx,3)) for m,v in raw)))
        ce=tuple(r.collision_energy_ev) if isinstance(r.collision_energy_ev,(list,tuple,np.ndarray)) else ()
        item=dict(source="np-examples",instrument=r.instrument_type or "unknown",ce=ce,precursor=float(r.precursor_mz),fp=fp,peaks=peaks)
        cond=(item["instrument"],ce)
        if cond not in rr or fp<rr[cond]["fp"]:rr[cond]=item
    return pick_query(list(rr.values())) if rr else []


def job(mid,ss):
    if mid in ctl["external_hits"]:return "protected_external",None
    if ev[mid]>=.90:return "protected_internal",None
    qs=measurements(qtab[qtab.molecule_id==mid])
    if not qs:return "no_positive_protonated_spectra",None
    for anchor in ss[:5]:
        m=bare(anchor)
        if m is None or not m.HasSubstructMatch(TERTIARY) and not m.HasSubstructMatch(OXIDE):continue
        mass=desc.CalcExactMolWt(m)
        used=[s for s in qs if abs(s["precursor"]/(mass+PROTON)-1)<=1e-5]
        if not used:continue
        for core in sorted(oxide_cores(m)|hydroxyl_cores(m),key=lambda s:digest("R74-core"+s)):
            cand={};side=defaultdict(set)
            for s,t in variants("amine",core).items():
                k=key(s)
                if k:cand[k]=s;side[k].add(t)
            if key(anchor) not in cand or len(cand)<4 or not all(any(ts=={t} for ts in side.values()) for t in CLASSES):continue
            assert all(abs(desc.CalcExactMolWt(bare(s))-mass)<1e-6 for s in cand.values())
            return "eligible",dict(mid=mid,qs=used,cand=cand,core=core,mass=mass,ss=ss,anchor=key(anchor))
    return "no_eligible_anchor",None


for mid,joined in base.itertuples(index=False):
    ss=joined.split(";");reason,j=job(mid,ss);reasons[mid]=reason
    if j:jobs.append(j)
print("Pre-label coverage",dict(Counter(reasons.values())),flush=True)
screen={}
if jobs:
    lut=pq.read_table(ROOT/"experiments/r70_parent_feasibility_census/upload/reference_identity_lookup.parquet",use_threads=False)
    lookup=dict(zip(lut["normalized_smiles"].to_pylist(),lut["metric_key"].to_pylist()))
    rows=pq.read_table(ROOT/"experiments/r27_fragment_presence_student/sources/structures.parquet",
        columns=["smiles","inchikey14","identity_group","n_pos","n_heavy","mono_mass","libs"],use_threads=False).to_pylist()
    mask=read(ROOT/"experiments/r69_fresh_mass_confirmation/consumers/upload/reference_mask.json")
    blocked={key(s) for joined in base.smiles for s in joined.split(";")}
    blocked.update(k for j in jobs for k in j["cand"])
    blocked.update(mask["forbidden_metric_keys"])
    byk=defaultdict(list);groups=set();raw=set(mask["forbidden_raw_keys"])
    for r in rows:
        k=lookup[r["smiles"]];byk[k].append(r)
        if "np-examples" in r["libs"]:blocked.add(k)
    while True:
        for k in list(blocked):
            for r in byk.get(k,[]):groups.add(r["identity_group"]);raw.add(r["inchikey14"])
        extra={k for k,rr in byk.items() if k not in blocked and any(r["identity_group"] in groups or r["inchikey14"] in raw for r in rr)}
        if not extra:break
        blocked.update(extra)
    gen=fg.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    library=[];taken_groups=set();taken_raw=set();want=np.array([j["mass"] for j in jobs])
    for k,rr in sorted((k,v) for k,v in byk.items() if k and k not in blocked):
        good=[r for r in rr if r["n_pos"] and r["n_heavy"]<=65 and 75<=r["mono_mass"]<=850 and "N" in r["smiles"] and "." not in r["smiles"]]
        if not good or any(r["identity_group"] in taken_groups or r["inchikey14"] in taken_raw for r in rr):continue
        r=good[0];dm=np.abs(want-r["mono_mass"])
        if not ((dm>=1.99)&(dm<=100.01)).any():continue
        m=bare(r["smiles"])
        if m is None or not (m.HasSubstructMatch(TERTIARY) or m.HasSubstructMatch(OXIDE)):continue
        library.append((k,desc.CalcExactMolWt(m),gen.GetFingerprint(m)))
        taken_groups.update(v["identity_group"] for v in rr);taken_raw.update(v["inchikey14"] for v in rr)
    selected={}
    for j in jobs:
        subset=[v for v in library if 2<=abs(v[1]-j["mass"])<=100];fps=[v[2] for v in subset]
        keys=sorted(j["cand"],key=lambda k:digest("R73-order"+k))
        t=np.array([DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(bare(j["cand"][k])),fps) for k in keys])
        valid=np.flatnonzero((t.min(axis=0)>=.30)&(t.max(axis=0)>=.50))
        orders=[sorted(valid,key=lambda ix:(-t[i,ix],subset[ix][0]))[:64] for i in range(len(keys))]
        picks=list(dict.fromkeys(ix for level in zip(*orders) for ix in level))[:64]
        j["neighbors"]=[(subset[ix][0],t[:,ix]) for ix in picks];j["keys"]=keys
        selected.update({subset[ix][0]:subset[ix][1] for ix in picks})
    assert not set(selected)&blocked
    donors=fetch({r["smiles"]:k for k in selected for r in byk[k]},selected) if selected else {}
    for rr in donors.values():arrays(rr)
    for j in jobs:
        mid=j["mid"];qs=j["qs"];arrays(qs);vv=[];tt=[];used=[]
        for donor,sim in j["neighbors"]:
            refs={}
            for r in sorted(donors.get(donor,[]),key=lambda s:conditions(s,qs)):
                if r["fp"] not in refs and not any(duplicate(q,r) for q in qs):refs[r["fp"]]=r
                if len(refs)==4:break
            if refs:
                vv.append(np.mean([max(cosine(q,r,True) for r in refs.values()) for q in qs]));tt.append(sim);used.append(donor)
            if len(used)==16:break
        screen[mid]=dict(n_donors=len(used),donors=used,n_variants=len(j["cand"]),anchor=j["anchor"],max_sim=max(vv,default=0))
        if len(used)<2:reasons[mid]="insufficient_donors";continue
        weights=np.exp(8*np.array(tt).T);score=(weights/weights.sum(axis=1,keepdims=True))@np.array(vv)
        scores=dict(zip(j["keys"],score));best=min(scores,key=lambda k:(-round(scores[k],10),mass_tie(k)))
        order=[key(s) for s in j["ss"]];ref=[scores[k] for k in order[:2] if k in scores] or [scores[j["anchor"]]]
        margin=float(scores[best]-max(ref));screen[mid].update(winner=best,margin=margin,already_rank=order.index(best)+1 if best in order else None)
        if best in order[:3]:reasons[mid]="winner_already_in_top3";continue
        if margin<.01 or max(vv)<.35:reasons[mid]="insufficient_spectral_evidence";continue
        new=j["ss"][:2]+[j["cand"][best]]+[s for s in j["ss"][2:] if key(s)!=best]
        new=new[:25];assert new[:2]==j["ss"][:2] and len({key(s) for s in new})==len(new)
        affected_rows[mid]=";".join(new);reasons[mid]="promoted"
out=base.copy();out["smiles"]=[affected_rows.get(mid,s) for mid,s in base.itertuples(index=False)]
assert len(out)==40 and out.molecule_id.equals(base.molecule_id)
out.to_csv(W/"treatment.csv",index=False)
put(W/"experiment_lock.json",dict(utc=utc(),baseline=ctl["sha256"],treatment=sha(W/"treatment.csv"),
    protocol=sha(LOCAL/"PROTOCOL.txt"),code=sha(Path(__file__)),counts=dict(Counter(reasons.values())),reasons=reasons,screen=screen))
print("R74 frozen",dict(Counter(reasons.values())),flush=True)

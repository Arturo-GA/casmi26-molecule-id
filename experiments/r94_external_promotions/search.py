"""Replay the native library search and extract evidence for each proposed promotion."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from common import EXP,HATA,HERE,LOOKUP,MB,RESULTS,ROOT,WORK,massbank_rows,read,save,sha

sys.path.insert(0,str(ROOT/"tools"))
from metric_key import metric_key

FEATURES=["cosine","matched","margin","runner_cos","nonprec_cosine","nonprec_matched","query_explained",
          "reference_explained","mass_error_ppm","support_scans","fraction_supported","second_scan","same_adduct"]


@njit(cache=True)
def match(qm,qi,rm,ri,qp,rp):
    # Native V589 sorts equal products by descending query and reference peak index.
    qa=np.sqrt(qi)
    ra=np.sqrt(ri)
    qa=qa/(np.linalg.norm(qa)+1e-12)
    ra=ra/(np.linalg.norm(ra)+1e-12)
    edges=[(0.,0,0)]
    edges.pop()
    for i in range(len(qm)):
        lo=np.searchsorted(rm,qm[i]-.015)
        hi=np.searchsorted(rm,qm[i]+.015,side="right")
        for j in range(lo,hi):
            edges.append((qa[i]*ra[j],i,j))
    edges.sort(reverse=True)
    uq=np.zeros(len(qm),np.bool_)
    ur=np.zeros(len(rm),np.bool_)
    q_frag=np.sum(qa[qm<qp-1.]**2)
    r_frag=np.sum(ra[rm<rp-1.]**2)
    score=frag=explq=explr=0.
    n=nfrag=0
    for weight,i,j in edges:
        if uq[i] or ur[j]:
            continue
        uq[i]=True
        ur[j]=True
        score+=weight
        n+=1
        if qm[i]<qp-1. and rm[j]<rp-1.:
            frag+=weight
            explq+=qa[i]*qa[i]
            explr+=ra[j]*ra[j]
            nfrag+=1
    return score,n,frag/max((q_frag*r_frag)**.5,1e-14),nfrag,explq/max(q_frag,1e-14),explr/max(r_frag,1e-14)


def peaks(m,i,prec=None):
    m=np.asarray(m,dtype=np.float64)
    i=np.asarray(i,dtype=np.float64)
    use=(m>0)&(i>0)
    if prec is not None:
        use&=m<=prec+.5
    m,i=m[use],i[use]
    order=np.argsort(m)
    return m[order],i[order]


def fingerprint(m,i):
    if not len(m):
        return b""
    matrix=np.column_stack((np.rint(m*1000),np.rint(i/i.max()*1000))).astype("<i8")
    return hashlib.sha256(matrix.tobytes()).digest()


def key_reader():
    official=pd.read_parquet(LOOKUP,columns=["normalized_smiles","metric_key"]).dropna()
    catalogue=pd.read_parquet(EXP/"r35_open_retrieval/catalogue/representations.parquet",columns=["smiles","key"]).dropna()
    known=dict(zip(catalogue.smiles,catalogue.key))
    known.update(zip(official.normalized_smiles,official.metric_key))
    @lru_cache(maxsize=120000)
    def key(s):
        return known[s] if s in known else metric_key(s)
    return key


def in_window(values,observed):
    # Filter the reference file once. The exact per-query interval is applied in search_one.
    j=np.searchsorted(observed,values)
    a=observed[np.maximum(0,j-1)]
    b=observed[np.minimum(len(observed)-1,j)]
    return (np.abs(values-a)<=a*1.e-5+.00200001)|(np.abs(values-b)<=b*1.e-5+.00200001)


def observations(stage):
    df=pd.read_parquet(WORK/"queries.parquet")
    if stage=="dual":
        df=df[df.molecule_id.isin(read(WORK/"reserve_indices.json"))]
    data=defaultdict(list)
    fingerprints=set()
    for r in df.sort_values(["molecule_id","spectrum_id"]).itertuples():
        q=float(r.precursor_mz)
        m,i=peaks(r.ms2_mzs,r.ms2_normalized_intensities,q)
        fingerprints.add(fingerprint(m,i))
        # Library files may preserve peaks above the precursor.
        full_m,full_i=peaks(r.ms2_mzs,r.ms2_normalized_intensities)
        fingerprints.add(fingerprint(full_m,full_i))
        data[r.molecule_id].append((q,1 if r.ionization_mode=="positive" else -1,m,i,r.adduct))
    return data,fingerprints,np.sort(df.precursor_mz.unique())


def reference_bank(stage,observed,fingerprints,key):
    entries=[]
    duplicates=set()
    if stage=="dual":
        h=pd.read_parquet(HATA/"ext_meta.parquet")
        h=h[in_window(h.precursor_mz.to_numpy(),observed)]
        mz=np.load(HATA/"ext_mz.npy",mmap_mode="r")
        it=np.load(HATA/"ext_in.npy",mmap_mode="r")
        for r in h.itertuples():
            m,i=peaks(mz[r.Index],it[r.Index])
            if len(m)<3:
                continue
            entries.append((float(r.precursor_mz),1 if "pos" in str(r.ionization_mode).lower() else -1,m,i,
                            str(r.normalized_smiles),f"H{r.Index}",str(r.adduct)))
    mb=pd.read_parquet(MB,columns=["spectrum_id","smiles","mzs","intensities","exact_mass","ion_mode","adduct","is_casmi_subset"])
    if stage=="independent":
        mb=mb.loc[massbank_rows().index]
    else:
        mb=mb[(~mb.is_casmi_subset.astype(bool))&mb.smiles.notna()]
    mb=mb.copy()
    mb["sign"]=np.where(mb.ion_mode.astype(str).str.lower().str.contains("pos"),1,-1)
    mb["prec"]=mb.exact_mass+1.007276*mb.sign
    mb=mb[in_window(mb.prec.to_numpy(),observed)]
    for r in mb.itertuples():
        m,i=peaks(r.mzs,r.intensities)
        if len(m)<3:
            continue
        entries.append((r.prec,r.sign,m,i,str(r.smiles),r.spectrum_id,str(r.adduct)))
    keep=[]
    for item in entries:
        p,_,m,i,_,name,_=item
        clipped=m<=p+.5
        if fingerprint(m,i) in fingerprints or fingerprint(m[clipped],i[clipped]) in fingerprints:
            duplicates.add(name)
            if stage=="independent":
                continue
        keep.append(item)
    keep.sort(key=lambda r:r[0])
    return keep,np.array([e[0] for e in keep]),duplicates


def search_one(scans,bank,prec,key):
    choices=defaultdict(list)
    have=set()
    for scan,(q,mode,m,i,adduct) in enumerate(scans):
        tol=q*1e-5+.002
        lo,hi=prec.searchsorted([q-tol,q+tol],side="left")
        hi=prec.searchsorted(q+tol,side="right")
        for j in range(lo,hi):
            p,sign,rm,ri,smi,ref,radduct=bank[j]
            if mode!=sign:
                continue
            k=key(smi)
            if not k:
                # Keep the original candidate in the native numeric contest.
                k="invalid:"+smi
            have.add(k)
            z=match(m,i,rm,ri,q,p)
            if z[1]>=4 and z[0]>=.25:
                choices[k].append((z[0],scan,j,smi,ref,z[1:],abs(q-p)*1e6/q,float(adduct==radduct)))
    return choices,have


def summarize(choices,blocked,scan_count,duplicates):
    best={}
    for k,items in choices.items():
        if k in blocked:
            continue
        best[k]=max(items,key=lambda v:(v[0],-v[1],-v[2]))
    if not best:
        return {"hit":False}
    sequence=sorted(best,key=lambda k:(-best[k][0],best[k][1],best[k][2]))
    k=sequence[0]
    score,scan,j,smi,ref,z,ppm,same_adduct=best[k]
    if score<.80:
        return {"hit":False}
    runner=best[sequence[1]][0] if len(sequence)>1 else 0.
    per_scan=np.zeros(scan_count)
    for x in choices[k]:
        per_scan[x[1]]=max(per_scan[x[1]],x[0])
    support=int((per_scan>=.75).sum())
    second=sorted(per_scan,reverse=True)[1] if scan_count>1 else 0.
    values=[score,z[0],score-runner,runner,z[1],z[2],z[3],z[4],ppm,support,support/scan_count,second,same_adduct]
    assert np.isfinite(values).all()
    return dict(hit=True,key=k,smiles=smi,reference=ref,copy_of_query=ref in duplicates,features=dict(zip(FEATURES,map(float,values))))


def run(stage):
    panel=read(RESULTS/"panel.json")
    assert sha(WORK/"queries.parquet")==panel["queries"] and sha(MB)==panel["massbank"]
    if stage=="dual":
        checks=read(EXP/"r80_v589_polarity/recovery_v1.json")["sources"]
        for name,expected in checks["takumuhata/casmi26-extlib"]["sha256"].items():
            assert sha(HATA/name)==expected
    scans,fps,observed=observations(stage)
    key=key_reader()
    bank,prec,dups=reference_bank(stage,observed,fps,key)
    # Only the curator's withdrawal manifest enters the alternative library. Availability
    # is logged for the evaluator separately; neither the label nor availability is a feature.
    mask=read(WORK/"withdrawal.json")
    out={}
    availability={}
    totals=0
    for n,(q,views) in enumerate(sorted(scans.items()),1):
        options,have=search_one(views,bank,prec,key)
        banned=set(mask[q])
        availability[q]=bool(have&banned)
        out[q]={mode:summarize(options,excluded,len(views),dups) for mode,excluded in (("open",set()),("withdrawn",banned))}
        totals+=out[q]["open"]["hit"]
        if n%400==0:
            print(stage,n,flush=True)
    dest=WORK/f"{stage}_events.json"
    save(dest,out)
    save(WORK/f"{stage}_availability.json",availability)
    save(RESULTS/f"{stage}_search.json",dict(queries=len(out),usable_references=len(bank),duplicate_records=len(dups),
          hits=totals,events=sha(dest),availability=sha(WORK/f"{stage}_availability.json"),program=sha(HERE/"search.py"),
          reference_filter=sha(HERE/"common.py"),withdrawal=sha(WORK/"withdrawal.json"),panel=sha(RESULTS/"panel.json")))
    print(stage,"terminado",len(out),"eventos",totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["independent","dual"])
    run(p.parse_args().stage)

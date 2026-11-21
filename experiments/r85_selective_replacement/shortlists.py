"""Freeze the common R84 proposals and candidate pools before estimating confidence."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,OLD_CACHE,PREV,R80_CACHE,read,save,sha
from catalog_trial import candidate_sets
from compare import ADDUCT_MASS,matched_donors
from controls_compare import endpoints
from features import condition_pair,fingerprint
from protected import decision,exact_mass,model


def queries(path):
    out=defaultdict(list)
    for r in pq.read_table(path).to_pylist():
        out[r["molecule_id"]].append(r)
    return dict(out)


def normalized_readouts(structures,weights):
    """Precompute structural factors of the two frozen centered cosine scores."""
    out=[np.empty((len(structures),257),np.float32) for _ in weights]
    for a in range(0,len(structures),256):
        batch=structures[a:a+256]
        fp=np.stack([fingerprint(s) for s in batch]).astype(np.float32)
        for mat,w in zip(out,weights):
            h=np.maximum(0.,fp@w["w1"].T+w["b1"])
            norm=np.maximum(np.linalg.norm(h@w["w2"].T+w["b2"],axis=1),1e-8)
            mat[a:a+len(batch),:256]=h/norm[:,None]
            mat[a:a+len(batch),256]=1./norm
    return out


def projected(readout,ids,weights,observed):
    values=[]
    for h,w,y in zip(readout,weights,observed):
        v=y-w["mean"]
        v=v/max(1e-8,np.linalg.norm(v))
        q=np.r_[w["w2"].T@v,w["b2"]@v]
        values.append(h[ids]@q)
    return np.stack(values,axis=1)


def short(items,keys,matrix,mass):
    base=list(items[:25]);basekeys=list(keys[:25])
    if not base:
        return dict(smiles=[],keys=[],n=0,proposal=None,eligible=False)
    outside=np.flatnonzero(~np.isin(keys,basekeys))
    best=int(outside[int(np.argmax(matrix[outside].mean(1)))]) if len(outside) else None
    eligible=None
    if abs(exact_mass(base[0])-mass)<=max(.003,15.e-6*mass):
        eligible=decision(matrix[:25],matrix,keys,set(basekeys))
    if eligible is not None: assert best==eligible
    take=list(range(len(base)))+([best] if best is not None else [])
    return dict(smiles=[items[i] for i in take],keys=[keys[i] for i in take],n=len(base),proposal=best,
                eligible=eligible is not None,universe=len(items),score40_60=matrix[take].astype(float).tolist())


def main():
    manifest=read(HERE/"references.json")
    assert sha(CACHE/"reference_queries.parquet")==manifest["reference_queries"]
    spectral=queries(CACHE/"reference_queries.parquet")
    split=pd.read_csv(CACHE/"reference_truth.csv",usecols=["query","split"]).set_index("query").split.to_dict()
    pairs={q:v for q,rs in spectral.items() if (v:=condition_pair(rs)) is not None}
    masses={q:pair[0]-ADDUCT_MASS["[M+H]+"] for q,pair in pairs.items()}
    donors=matched_donors(pairs,split)
    print("catalogo de masa",len(masses),flush=True)
    groups,key=candidate_sets(masses)
    unique=sorted({s for g in groups.values() for s in g})
    index={s:i for i,s in enumerate(unique)}
    weights,_=model()
    print("proyecciones R83",len(unique),flush=True)
    readouts=normalized_readouts(unique,weights)
    result={}
    for q in spectral:
        if q not in pairs or not groups[q]:
            result[q]=dict(smiles=[],keys=[],n=0,eligible=False,proposal=None)
            continue
        items=groups[q]
        z=projected(readouts,[index[s] for s in items],weights,endpoints(spectral[q]))
        row=short(items,[key(s) for s in items],z,masses[q])
        row["eligible"]=row["eligible"] and q in donors
        result[q]=row
    save(CACHE/"reference_lists.json",result)
    official=read(OLD_CACHE/"r84_catalog.json")
    assert sha(OLD_CACHE/"r84_catalog.json")==read(PREV/"r84_catalog_lock.json")["sha256"]
    panel={}
    for q,entry in official["by_query"].items():
        panel[q]=short(entry["structures"],entry["keys"],np.asarray(entry["genuine"]),entry["neutral"])
    # For 187 unmatched or unpaired queries infer the baseline from the same mass window, without proposing.
    query_data=queries(R80_CACHE/"queries.parquet")
    missing={}
    for q,scans in query_data.items():
        if q in panel: continue
        pair=condition_pair(scans)
        missing[q]=pair[0]-ADDUCT_MASS["[M+H]+"] if pair is not None else float(np.median([r["precursor_mz"]-ADDUCT_MASS[r["adduct"]] for r in scans]))
    fallbacks,lookup=candidate_sets(missing)
    for q,items in fallbacks.items():
        panel[q]=dict(smiles=items[:25],keys=[lookup(s) for s in items[:25]],n=min(25,len(items)),eligible=False,proposal=None)
    # An absent pair needs a real baseline for unconditional reference metrics too.
    lack={q:float(np.median([r["precursor_mz"]-ADDUCT_MASS[r["adduct"]] for r in spectral[q]]))
          for q,v in result.items() if q not in pairs}
    if lack:
        fallback,lookup=candidate_sets(lack)
        for q,items in fallback.items():
            result[q]=dict(smiles=items[:25],keys=[lookup(s) for s in items[:25]],n=min(25,len(items)),eligible=False,proposal=None)
        save(CACHE/"reference_lists.json",result)
    assert len(panel)==500 and len(result)==3600
    save(CACHE/"panel_lists.json",panel)
    save(HERE/"list_lock.json",dict(reference=sha(CACHE/"reference_lists.json"),panel=sha(CACHE/"panel_lists.json"),
         external_matched=len(donors), external_paired=len(pairs), unique_candidates=len(unique)))
    print("acciones disponibles",sum(v["eligible"] for v in result.values()),sum(v["eligible"] for v in panel.values()),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

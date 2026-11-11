from collections import defaultdict
import math
from shared import PROTON, TRAIN, digest
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import numpy as np

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
PRIORITY=("enveda-180","riken","massbank","gnps")


def fetch(aliases,masses):
    store=defaultdict(dict)
    wanted=pa.array(list(aliases),type=pa.string())
    data=pq.ParquetFile(TRAIN)
    for g in range(data.num_row_groups):
        metadata=["normalized_smiles","adduct","ingest_lib","precursor_mz","ionization_mode","instrument_type","collision_energy_ev"]
        tab=data.read_row_group(g,columns=metadata,use_threads=False)
        ix=pc.indices_nonzero(pc.and_(pc.is_in(tab["normalized_smiles"],value_set=wanted),pc.equal(tab["adduct"],"[M+H]+")))
        if not len(ix): continue
        meta=tab.take(ix).to_pylist()
        raw=data.read_row_group(g,columns=["ms2_mzs","ms2_normalized_intensities"],use_threads=False).take(ix).to_pylist()
        for row,v in zip(meta,raw):
            key=aliases[row["normalized_smiles"]]
            source=row["ingest_lib"]
            precursor=row["precursor_mz"]
            if (not source or "nist" in source.lower() or "np-examples" in source.lower() or row["ionization_mode"]!="positive"
                or not precursor or not math.isfinite(precursor) or abs(precursor/(PROTON+masses[key])-1)>1e-5):
                continue
            pairs=[(float(m),float(y)) for m,y in zip(v["ms2_mzs"],v["ms2_normalized_intensities"])
                   if m>0 and y>0 and math.isfinite(m) and math.isfinite(y)]
            if not pairs: continue
            base=max(y for _,y in pairs)
            peaks=[(m,y/base) for m,y in pairs if 20<=m<=precursor-2 and y>=.01*base]
            if not peaks: continue
            peaks=sorted(sorted(peaks,key=lambda t:(-t[1],t[0]))[:40])
            fingerprint=digest(repr(sorted((round(m,3),round(y/base,3)) for m,y in pairs)))
            ce=tuple(row["collision_energy_ev"] or [])
            cond=(source,row["instrument_type"] or "unknown",ce)
            if cond not in store[key] or fingerprint<store[key][cond]["fp"]:
                store[key][cond]=dict(source=source,instrument=cond[1],ce=ce,precursor=precursor,peaks=peaks,fp=fingerprint)
    return {k:list(v.values()) for k,v in store.items()}


def pick_query(rows):
    source=min((r["source"] for r in rows),key=lambda s:(PRIORITY.index(s) if s in PRIORITY else len(PRIORITY),s))
    by_fp={r["fp"]:r for r in rows if r["source"]==source}
    return sorted(by_fp.values(),key=lambda r:digest("R73-condition"+r["fp"]))[:4]


def cosine(q,r,shifted=False):
    a,b=q["array"],r["array"]
    delta=a[:,0,None]-b[:,0]
    err=np.abs(delta)
    if shifted: err=np.minimum(err,np.abs(delta-(q["precursor"]-r["precursor"])))
    ii,jj=np.nonzero(err<=np.maximum(.005,a[:,0,None]*1e-5))
    if not len(ii): return 0.
    qa,ra=set(),set()
    total=0.
    for w,i,j in sorted(zip(a[ii,1]*b[jj,1],ii,jj),reverse=True):
        if i not in qa and j not in ra:
            total+=w
            qa.add(i)
            ra.add(j)
    return float(total) if not shifted or len(qa)>=3 else 0.


def arrays(rows):
    for r in rows:
        a=np.array(r["peaks"])
        a[:,1]=np.sqrt(a[:,1]/a[:,1].sum())
        r["array"]=a


def duplicate(a,b):
    if a["fp"]==b["fp"] or cosine(a,b)>=.995: return True
    small,large=sorted([a["peaks"],b["peaks"]],key=len)
    if len(small)<5: return False
    scales={}
    for mz,y in small:
        near=[(abs(mz-m),i,v/y) for i,(m,v) in enumerate(large) if abs(mz-m)<=.002]
        if near:
            _,i,s=min(near)
            scales.setdefault(i,s)
    if len(scales)<.85*len(small): return False
    med=np.median(list(scales.values()))
    return sum(abs(math.log(s/med))<=.05 for s in scales.values())>=.85*len(small)

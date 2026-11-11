"""Score anonymous spectra. No answer file, provenance of structures or family label is loaded."""
from functools import lru_cache
import sys
from common import OUT, PROTON, PV, ROOT, digest, put, read, sha, utc
import numpy as np
sys.path.insert(0,str(PV.parent))
from pv import H, fragment_masses


def mass_tie(key):
    return digest("R72-rank"+key)


@lru_cache(None)
def ions(smiles):
    masses = fragment_masses(smiles,max_breaks=2,max_bonds=128)
    if len(masses)<2:
        raise ValueError("Incomplete molecular graph: "+smiles)
    return np.unique(np.round(np.concatenate([masses+PROTON+d*H for d in (-2,-1,0,1,2)]),7))


def matches(mz, theory):
    tol = np.maximum(.005, mz*1e-5)
    i = theory.searchsorted(mz)
    left = theory[np.clip(i-1,0,len(theory)-1)]
    right = theory[np.minimum(i,len(theory)-1)]
    return np.minimum(abs(left-mz),abs(right-mz)) <= tol


def graph_scores(keys, candidates, spectra):
    total = np.zeros(len(keys))
    for spec in spectra:
        peaks = np.array(spec["peaks"])
        mz, w = peaks[:,0], np.sqrt(peaks[:,1])
        hits = np.array([matches(mz,ions(candidates[k])) for k in keys])
        idf = np.log((1+len(keys))/(1+hits.sum(axis=0)))
        total += hits @ (w*idf) / w.sum()
    return {k:float(v/len(spectra)) for k,v in zip(keys,total)}


def cosine(q, ref):
    a,b=np.array(q["peaks"]), np.array(ref["peaks"])
    mz,rz=a[:,0], b[:,0]
    ai,bi=np.sqrt(a[:,1]),np.sqrt(b[:,1])
    i,j=np.nonzero(np.abs(mz[:,None]-rz)<=np.maximum(.005,mz[:,None]*1e-5))
    used_a,used_b=set(),set()
    total=0.
    for value,x,y in sorted(zip(ai[i]*bi[j], i, j),reverse=True):
        if x not in used_a and y not in used_b:
            total+=value
            used_a.add(x)
            used_b.add(y)
    return float(total/(np.linalg.norm(ai)*np.linalg.norm(bi)))


def duplicate(q,r):
    if q["fp"]==r["fp"]:
        return True
    # Detect cross-library rounded copies on all retained ions, independent of rank.
    a,b=np.array(q["peaks"]),np.array(r["peaks"])
    return (len(a)==len(b) and np.all(np.abs(a[:,0]-b[:,0])<=.002) and
            np.all(np.abs(a[:,1]/a[:,1].max()-b[:,1]/b[:,1].max())<=.01))


def measured(k, qs, references):
    other=[r for r in references.get(k,[]) if r["source"]!=qs[0]["source"] and
           not any(duplicate(q,r) for q in qs)]
    if not other:
        return None
    def condition_distance(r):
        ds=[abs(x-y) for q in qs for x in q["ce"] for y in r["ce"]]
        return (not bool(ds), min(ds,default=0.), not any(r["instrument"]==q["instrument"] for q in qs),r["fp"])
    distinct={}
    for r in sorted(other,key=condition_distance):
        distinct.setdefault(r["fp"],r)
    refs=list(distinct.values())[:4]
    return sum(max(cosine(q,r) for r in refs) for q in qs)/len(qs)


def order(scores):
    return sorted(scores,key=lambda k:(-round(scores[k],12),mass_tie(k)))


def main():
    freeze=read(OUT/"freeze.json")
    for name,h in freeze["sha256"].items():
        if name.endswith(("answers.json","eligibility.json")):
            continue
        if sha(ROOT/name)!=h:
            raise ValueError("File changed after freeze: "+name)
    blocks=read(OUT/"fixed_catalog.json")
    queries=read(OUT/"queries.json")
    references=read(OUT/"references.json")
    rankings={}
    for qid,q in queries.items():
        b=blocks[q["block"]]
        keys=sorted(b["candidates"],key=mass_tie)
        assert all(abs(s["precursor"]/(b["mass"]+PROTON)-1)<=1e-5 for s in q["spectra"])
        graph=graph_scores(keys,b["candidates"],q["spectra"])
        empirical={k:v for k in keys if (v:=measured(k,q["spectra"],references)) is not None}
        rankings[qid]=dict(mass=keys,fragment=order(graph),scores=graph,
                           ref_mass=sorted(empirical,key=mass_tie),ref_fragment=order(empirical),ref_scores=empirical)
    put(OUT/"rankings.json",rankings)
    put(OUT/"rank_lock.json",dict(utc=utc(),rank_sha256=sha(OUT/"rankings.json"),freeze_sha256=sha(OUT/"freeze.json")))
    print("Rankings locked",len(rankings),flush=True)


if __name__=="__main__":
    main()

"""Anonymous rankings. The labels, historical identities and evaluation code are never loaded."""
from shared import ROOT,RUN,PROTON,read,put,sha,utc,digest,mass_tie
from spectra import arrays,duplicate,cosine
import numpy as np


def conditions(ref,qs):
    gaps=[abs(x-y) for q in qs for x in q["ce"] for y in ref["ce"]]
    return (not bool(gaps),min(gaps,default=0),not any(ref["instrument"]==q["instrument"] for q in qs),ref["fp"])


def refs_for_query(rows,qs):
    by_fp={}
    for r in sorted((r for r in rows if r["source"]!=qs[0]["source"]),key=lambda r:conditions(r,qs)):
        if r["fp"] in by_fp or any(duplicate(q,r) for q in qs): continue
        by_fp[r["fp"]]=r
        if len(by_fp)>=4: break
    return list(by_fp.values())


def rank_indices(keys,scores):
    # keys have already been put in deterministic mass-tie order.
    return np.argsort(-np.round(scores,10),axis=-1,kind="stable")


def main():
    freeze=read(RUN/"freeze.json")
    for name in ("catalog.json","queries.json","neighbors.json","donors.json","rank_analogs.py","shared.py","spectra.py"):
        p=(RUN if name.endswith(".json") else RUN.parent)/name
        assert sha(p)==freeze["sha256"][str(p.relative_to(ROOT))]
    catalog=read(RUN/"catalog.json");queries=read(RUN/"queries.json")
    donors=read(RUN/"donors.json");neighbors=read(RUN/"neighbors.json")
    for rows in donors.values(): arrays(rows)
    output={}
    for qid,q in sorted(queries.items()):
        b=catalog[q["block"]];qs=q["spectra"]
        keys=sorted(b["candidates"],key=mass_tie)
        assert all(abs(x["precursor"]/(b["mass"]+PROTON)-1)<=1e-5 for x in qs)
        arrays(qs)
        used=[];matrix=[];similarities=[]
        for neighbor in neighbors[q["block"]]:
            k=neighbor["key"]
            rr=refs_for_query(donors.get(k,[]),qs)
            if not rr: continue
            assert k not in keys and all(r["source"]!=qs[0]["source"] for r in rr)
            score=float(np.mean([max(cosine(spec,r,shifted=True) for r in rr) for spec in qs]))
            used.append(dict(key=k,ref_fps=[r["fp"] for r in rr],spectral=score))
            matrix.append([neighbor["tanimoto"][c] for c in keys])
            similarities.append(score)
            if len(used)>=16: break
        weights=np.exp(8*np.array(matrix).T) if used else np.empty((len(keys),0))
        rng=np.random.default_rng(int(digest("R73-null"+qid)[:16],16))
        scores=np.zeros(len(keys))
        # Store per-candidate top-3 status per permutation in compact bit strings.
        if len(used)>=2:
            weights/=weights.sum(axis=1,keepdims=True)
            sims=np.array(similarities)
            scores=weights@sims
            controls=np.array([rng.permutation(sims) for _ in range(500)])@weights.T
            perm_ranks=rank_indices(keys,controls)
            bits={k:np.packbits((perm_ranks[:,:3]==i).any(axis=1)).tobytes().hex() for i,k in enumerate(keys)}
        else:
            bits={k:np.packbits(np.full(500,i<3)).tobytes().hex() for i,k in enumerate(keys)}
        output[qid]=dict(mass=keys,analog=[keys[i] for i in rank_indices(keys,scores)],
                         scores={k:float(s) for k,s in zip(keys,scores)},refs=used,control_top3=bits)
    put(RUN/"rankings.json",output)
    put(RUN/"rank_lock.json",dict(utc=utc(),rankings=sha(RUN/"rankings.json"),freeze=sha(RUN/"freeze.json")))
    print("rankings locked",len(output))


if __name__=="__main__":
    main()

"""Exploratory source-policy sensitivity. Score, seal, then evaluate in a separate invocation."""
import csv
import sys
from collections import Counter
from shared import ROOT,HERE,RUN,CLASSES,digest,put,read,sha,utc,mass_tie
from rank_analogs import conditions,rank_indices
from spectra import arrays,cosine,duplicate
import numpy as np


def score():
    base=read(RUN/"freeze.json")
    names=["catalog.json","queries.json","neighbors.json","donors.json"]
    for name in names:
        assert sha(RUN/name)==base["sha256"][str((RUN/name).relative_to(ROOT))]
    put(RUN/"all_sources_plan.json",dict(utc=utc(),code=sha(__file__),primary_lock=sha(RUN/"rank_lock.json"),
        change="Permit both same-library and other-library spectra. Same mass gap, identities, near-copy filters, shared neighbors, scoring and permutation rules. Exploratory after primary coverage was measured."))
    blocks,queries,neighbors,donors=[read(RUN/name) for name in names]
    blocked={k for b in blocks.values() for k in b["candidates"]}
    assert not blocked&set(donors)
    for rows in donors.values(): arrays(rows)
    out={}
    for qid,q in sorted(queries.items()):
        qs=q["spectra"]; arrays(qs)
        keys=sorted(blocks[q["block"]]["candidates"],key=mass_tie)
        used=[]; T=[]; sim=[]
        for neigh in neighbors[q["block"]]:
            k=neigh["key"]
            ss={}
            for r in sorted(donors.get(k,[]),key=lambda r:conditions(r,qs)):
                if r["fp"] not in ss and not any(duplicate(s,r) for s in qs): ss[r["fp"]]=r
                if len(ss)>=4: break
            if not ss: continue
            used.append(dict(key=k,references=[(r["fp"],r["source"]) for r in ss.values()]))
            T.append([neigh["tanimoto"][c] for c in keys])
            sim.append(np.mean([max(cosine(s,r,shifted=True) for r in ss.values()) for s in qs]))
            if len(used)>=16: break
        rng=np.random.default_rng(int(digest("R73-null"+qid)[:16],16))
        if len(used)>=2:
            weights=np.exp(8*np.array(T).T)
            weights/=weights.sum(axis=1,keepdims=True)
            true=weights@np.array(sim)
            null=np.array([rng.permutation(sim) for _ in range(500)])@weights.T
        else:
            true=np.zeros(len(keys))
            null=np.zeros((500,len(keys)))
        control=rank_indices(keys,null)
        out[qid]=dict(mass=keys,analog=[keys[i] for i in rank_indices(keys,true)],refs=used,
            control={k:np.packbits((control[:,:3]==i).any(axis=1)).tobytes().hex() for i,k in enumerate(keys)})
    put(RUN/"all_sources_rankings.json",out)
    put(RUN/"all_sources_lock.json",dict(utc=utc(),rankings=sha(RUN/"all_sources_rankings.json"),plan=sha(RUN/"all_sources_plan.json")))


def evaluate():
    assert sha(RUN/"all_sources_rankings.json")==read(RUN/"all_sources_lock.json")["rankings"]
    assert sha(__file__)==read(RUN/"all_sources_plan.json")["code"]
    p=read(RUN/"all_sources_rankings.json");ans=read(RUN/"answers.json");primary=read(RUN/"rankings.json")
    queries=read(RUN/"queries.json"); donors=read(RUN/"donors.json");meta=read(RUN/"donor_structures.json")
    blocks=read(RUN/"catalog.json")
    for rr in donors.values(): arrays(rr)
    rec=[]; controls={}
    for qid,row in p.items():
        q=queries[qid]; a=ans[qid]; k=a["key"];qs=q["spectra"];arrays(qs)
        assert row["mass"]==primary[qid]["mass"]
        for r in row["refs"]:
            rk=r["key"]
            assert rk not in row["mass"] and 2<=abs(meta[rk]["mass"]-blocks[q["block"]]["mass"])<=100
            for h,source in r["references"]:
                sp=next(x for x in donors[rk] if x["fp"]==h and x["source"]==source)
                assert not any(duplicate(s,sp) for s in qs)
        rec.append(dict(id=qid,side=a["side"],n_refs=len(row["refs"]),n_refs_cross=len(primary[qid]["refs"]),
            mass_rank=row["mass"].index(k)+1,analog_rank=row["analog"].index(k)+1,
            analog_top3=" ".join(row["analog"][:3]),structural_scaffold=a["scaffold"]))
        controls[qid]=np.unpackbits(np.frombuffer(bytes.fromhex(row["control"][k]),dtype=np.uint8))[:500]
    def calc(rr):
        sh=np.sum([controls[r["id"]] for r in rr],axis=0)
        sc={}
        for r in rr: sc.setdefault(r["structural_scaffold"],[]).append(int(r["analog_rank"]<=3)-int(r["mass_rank"]<=3))
        pairs=np.array([[sum(v),len(v)] for v in sc.values()])
        boot=pairs[np.random.default_rng(7311).integers(len(pairs),size=(10000,len(pairs)))].sum(axis=1)
        return dict(n=len(rr),mass3=sum(r["mass_rank"]<=3 for r in rr),analog3=sum(r["analog_rank"]<=3 for r in rr),
            covered=sum(r["n_refs"]>=2 for r in rr),gain=sum(r["mass_rank"]>3>=r["analog_rank"] for r in rr),
            loss=sum(r["analog_rank"]>3>=r["mass_rank"] for r in rr),shuffled=float(sh.mean()),
            shuffled_p=float((1+(sh>=sum(r["analog_rank"]<=3 for r in rr)).sum())/501),
            scaffold_interval=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist())
    summary={s:calc([r for r in rec if r["side"]==s]) for s in CLASSES}
    summary["all"]=calc(rec)
    summary["covered"]=calc([r for r in rec if r["n_refs"]>=2])
    with (RUN/"all_sources_per_molecule.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rec[0].keys());w.writeheader();w.writerows(rec)
    put(RUN/"all_sources_summary.json",summary)
    print(summary)


if __name__=="__main__":
    {"score":score,"evaluate":evaluate}[sys.argv[1]]()

"""Open the answers after checking the ranking seal. Re-audit actual donor identities and spectra."""
import csv
from collections import Counter,defaultdict
from statistics import median
from shared import *
from spectra import arrays,duplicate
import numpy as np
import pyarrow.parquet as pq
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg

lock=read(RUN/"rank_lock.json");freeze=read(RUN/"freeze.json")
assert sha(RUN/"freeze.json")==lock["freeze"] and sha(RUN/"rankings.json")==lock["rankings"]
assert all(sha(ROOT/p)==h for p,h in freeze["sha256"].items())
ans=read(RUN/"answers.json");pred=read(RUN/"rankings.json");qs=read(RUN/"queries.json");blocks=read(RUN/"catalog.json")
neighbors=read(RUN/"neighbors.json");meta=read(RUN/"donor_structures.json");donors=read(RUN/"donors.json")
panel_keys={a["key"] for a in ans.values()}
all_candidates={k for b in blocks.values() for k in b["candidates"]}
assert set(qs)==set(pred)==set(ans) and len(panel_keys)==len(qs)
assert not all_candidates&set(donors)
assert len({a["core"] for a in ans.values()})==len(ans)
previous=read(PREV/"run/fixed_catalog.json")
assert not panel_keys&{k for b in previous.values() for k in b["candidates"]}

# Reconcile the raw InChIKey and identity-group aliases independently of the preparation sets.
t=pq.read_table(ROOT/"experiments/r70_parent_feasibility_census/upload/reference_identity_lookup.parquet",
                columns=["normalized_smiles","metric_key"],use_threads=False)
lookup=dict(zip(t[0].to_pylist(),t[1].to_pylist()))
ix=pq.read_table(ROOT/"experiments/r27_fragment_presence_student/sources/structures.parquet",
                 columns=["smiles","inchikey14","identity_group"],use_threads=False)
mapping=defaultdict(set)
for s,raw,g in zip(*(col.to_pylist() for col in ix.columns)):
    k=lookup[s]
    if k in all_candidates or k in donors:
        mapping[k].update([("group",g),("raw",raw)])
assert not set().union(*(mapping[k] for k in all_candidates))&set().union(*(mapping[k] for k in donors))
for rows in donors.values(): arrays(rows)
gen=fg.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
records=[];nulls={}
for qid,p in pred.items():
    a=ans[qid];k=a["key"];q=qs[qid];b=blocks[q["block"]];spec=q["spectra"]
    arrays(spec)
    assert set(p["mass"])==set(p["analog"])==set(b["candidates"]) and k in p["mass"]
    assert len(p["refs"])==len({x["key"] for x in p["refs"]})
    fps={}
    for c,s in b["candidates"].items():
        m=bare(s)
        assert metric_key(s)==c and desc.CalcMolFormula(m)==b["formula"] and abs(desc.CalcExactMolWt(m)-b["mass"])<1e-6
        fps[c]=gen.GetFingerprint(m)
    for ref in p["refs"]:
        rk=ref["key"];s=meta[rk]["smiles"];m=bare(s);rfp=gen.GetFingerprint(m)
        assert metric_key(s)==rk and rk not in all_candidates
        assert 2<=abs(desc.CalcExactMolWt(m)-b["mass"])<=100 and (m.HasSubstructMatch(TERTIARY) or m.HasSubstructMatch(OXIDE))
        sims=[DataStructs.TanimotoSimilarity(rfp,fp) for fp in fps.values()]
        assert min(sims)>=.30 and max(sims)>=.50
        for h in ref["ref_fps"]:
            choices=[d for d in donors[rk] if d["fp"]==h and d["source"]!=spec[0]["source"]]
            assert choices and all(not duplicate(z,choices[0]) for z in spec)
    direct=round(p["scores"][k]-max(p["scores"][v] for v in a["opposites"]),10)
    nulls[qid]=np.unpackbits(np.frombuffer(bytes.fromhex(p["control_top3"][k]),dtype=np.uint8))[:500]
    records.append(dict(id=qid,key=k,formula=b["formula"],side=a["side"],scaffold=a["scaffold"],
                        n=len(p["mass"]),n_refs=len(p["refs"]),n_spectra=len(spec),source=spec[0]["source"],
                        mass_rank=p["mass"].index(k)+1,analog_rank=p["analog"].index(k)+1,
                        direct_margin=direct,mass_top3=" ".join(p["mass"][:3]),analog_top3=" ".join(p["analog"][:3])))


def report(rr):
    if not rr: return {"n":0}
    n=len(rr)
    gain=sum(r["mass_rank"]>3>=r["analog_rank"] for r in rr)
    loss=sum(r["analog_rank"]>3>=r["mass_rank"] for r in rr)
    actual=sum(r["analog_rank"]<=3 for r in rr)
    null=np.sum([nulls[r["id"]] for r in rr],axis=0)
    def interval(group):
        vv=defaultdict(list)
        for r in rr: vv[r[group]].append(int(r["analog_rank"]<=3)-int(r["mass_rank"]<=3))
        sums=np.array([(sum(v),len(v)) for v in vv.values()])
        draw=sums[np.random.default_rng(7311).integers(len(sums),size=(10000,len(sums)))].sum(axis=1)
        return np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist()
    size=[r["n"] for r in rr];cov=[r["n_refs"] for r in rr]
    return dict(n=n,top3_mass=sum(r["mass_rank"]<=3 for r in rr),top3_analog=actual,gain=gain,loss=loss,
                top1_mass=sum(r["mass_rank"]==1 for r in rr),top1_analog=sum(r["analog_rank"]==1 for r in rr),
                random_mass_expected=sum(3/v for v in size),catalog=[min(size),median(size),max(size)],
                n_covered=sum(v>=2 for v in cov),reference_counts=[min(cov),median(cov),max(cov)],
                shuffled_avg=float(null.mean()),shuffled_interval=np.quantile(null,[.025,.975]).tolist(),
                shuffled_p=float((1+(null>=actual).sum())/(1+len(null))),
                distinct_scaffolds=len({r["scaffold"] for r in rr}),ci_scaffold=interval("scaffold"),ci_core=interval("id"),
                direct_win_tie_loss=[sum(r["direct_margin"]>0 for r in rr),sum(r["direct_margin"]==0 for r in rr),sum(r["direct_margin"]<0 for r in rr)],
                sources=dict(Counter(r["source"] for r in rr)))


summary={s:report([r for r in records if r["side"]==s]) for s in CLASSES}
summary["all"]=report(records)
summary["covered"]=report([r for r in records if r["n_refs"]>=2])
summary["query_spectra"]=sum(r["n_spectra"] for r in records)
summary["distinct_used_analogs"]=len({x["key"] for p in pred.values() for x in p["refs"]})
summary["utc"]=utc()
with (RUN/"per_molecule.csv").open("x",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=records[0].keys())
    writer.writeheader();writer.writerows(records)
put(RUN/"summary.json",summary)
print(summary)

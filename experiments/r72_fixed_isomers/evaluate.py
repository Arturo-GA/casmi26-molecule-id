import csv
from collections import Counter, defaultdict
from statistics import median
from common import OUT, HERE, ROOT, FAMILIES, read, sha, put, utc
import numpy as np

lock=read(OUT/"rank_lock.json")
assert sha(OUT/"rankings.json")==lock["rank_sha256"] and sha(OUT/"freeze.json")==lock["freeze_sha256"]
for path,h in read(OUT/"freeze.json")["sha256"].items():
    assert sha(ROOT/path)==h,path
pred=read(OUT/"rankings.json")
answers=read(OUT/"answers.json")
queries=read(OUT/"queries.json")
blocks=read(OUT/"fixed_catalog.json")
assert set(answers)==set(queries)==set(pred)
assert len({v["key"] for v in answers.values()})==len(answers)
records=[]
for qid,p in pred.items():
    a=answers[qid]; q=queries[qid]; b=blocks[q["block"]]; k=a["key"]
    assert set(p["mass"])==set(p["fragment"])==set(b["candidates"])
    assert k in p["mass"] and a["opponents"] and all(i in p["mass"] for i in a["opponents"])
    for arm, ma, fr, sc in [("graph","mass","fragment","scores"),("reference","ref_mass","ref_fragment","ref_scores")]:
        pool=p[ma]
        opp=[i for i in a["opponents"] if i in pool]
        if not opp or k not in pool or (arm=="reference" and len(pool)<4):
            continue
        margin=round(p[sc][k]-max(p[sc][i] for i in opp),12)
        rr=dict(id=qid, family=a["family"],arm=arm, block=a["block"],formula=b["formula"],
                key=k, smiles=b["candidates"][k],side="/".join(a["side"]),n=len(pool),
                source=q["spectra"][0]["source"],spectra=len(q["spectra"]),
                rival_count=len(opp),documented_rivals=len(set(opp)&set(a["observed_opponents"])),
                mass_rank=pool.index(k)+1,fragment_rank=p[fr].index(k)+1,margin_to_best_direct=margin,
                mass_top3=" ".join(pool[:3]),fragment_top3=" ".join(p[fr][:3]))
        records.append(rr)
with (OUT/"per_molecule.csv").open("x",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys())
    w.writeheader();w.writerows(records)


def summarize(rr):
    n=len(rr)
    if not n: return {"n":0}
    gains=sum(r["mass_rank"]>3>=r["fragment_rank"] for r in rr)
    losses=sum(r["fragment_rank"]>3>=r["mass_rank"] for r in rr)
    groups=defaultdict(list)
    for r in rr:
        groups[r["block"]].append(int(r["fragment_rank"]<=3)-int(r["mass_rank"]<=3))
    a=np.array([(sum(v),len(v)) for v in groups.values()])
    samples=a[np.random.default_rng(72011).integers(0,len(a),size=(5000,len(a)))].sum(axis=1)
    ci=np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()
    return dict(n=n,blocks=len(a),catalog=[min(r["n"] for r in rr),median(r["n"] for r in rr),max(r["n"] for r in rr)],
                mass3=sum(r["mass_rank"]<=3 for r in rr),frag3=sum(r["fragment_rank"]<=3 for r in rr),
                mass1=sum(r["mass_rank"]==1 for r in rr),frag1=sum(r["fragment_rank"]==1 for r in rr),
                random3_expected=sum(min(3,r["n"])/r["n"] for r in rr),gain=gains,loss=losses,
                paired_delta_ci_block=ci,has_documented=sum(r["documented_rivals"]>0 for r in rr),
                direct_win=sum(r["margin_to_best_direct"]>0 for r in rr),
                direct_tie=sum(r["margin_to_best_direct"]==0 for r in rr),
                direct_loss=sum(r["margin_to_best_direct"]<0 for r in rr),
                sources=dict(Counter(r["source"] for r in rr)), sides=dict(Counter(r["side"] for r in rr)))


summary={}
for name,arm,primary in [("primary","graph",True),("small","graph",False),("standards","reference",True)]:
    sel=[r for r in records if r["arm"]==arm and (r["n"]>=4)==primary]
    summary[name]={f:summarize([r for r in sel if r["family"]==f]) for f in FAMILIES}
    summary[name]["total"]=summarize(sel)
g=[r for r in records if r["arm"]=="graph" and r["n"]>=4]
summary["primary_doc"]=summarize([r for r in g if r["documented_rivals"]])
summary["primary_only_generated"]=summarize([r for r in g if not r["documented_rivals"]])
summary["utc"]=utc()
put(OUT/"summary.json",summary)
print(summary)

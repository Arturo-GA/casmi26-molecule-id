"""After reveal, check identities and sensitivity to cross-library copies. No changes to frozen rankings."""
import math
from collections import Counter
from statistics import median
from common import OUT, ROOT, read, put
from chem import bare, desc
from metric_key import metric_key
from rank import cosine, duplicate, measured, order

q=read(OUT/"queries.json")
ref=read(OUT/"references.json")
ans=read(OUT/"answers.json")
pred=read(OUT/"rankings.json")
blocks=read(OUT/"fixed_catalog.json")
for b in blocks.values():
    for k,s in b["candidates"].items():
        m=bare(s)
        assert metric_key(s)==k and desc.CalcMolFormula(m)==b["formula"]
        assert abs(desc.CalcExactMolWt(m)-b["mass"])<1e-6
for f in ["coumarin","amine","cephem"]:
    assert sum(a["family"]==f for a in ans.values())<=32
old=read(ROOT/"experiments/r71_chemical_case_review/evaluation_v1/case_results.json")["records"]
old_keys={r["true_metric_key"] for r in old}|{c["official_key"] for r in old for c in r["choices"]}
assert not old_keys.intersection(a["key"] for a in ans.values())


def copy_like(a,b):
    # Strict sensitivity screen; may also remove genuine, independently measured spectra.
    if duplicate(a,b):
        return True
    small,large=sorted([a["peaks"],b["peaks"]],key=len)
    if len(small)<5:
        return cosine(a,b)>=.995
    # Inclusion of a normalized subset identifies trimmed/re-scaled spectra.
    pairs=[]
    for mz,intensity in small:
        candidates=[(abs(mz-m),i,v) for i,(m,v) in enumerate(large) if abs(m-mz)<=.002]
        if candidates:
            _,i,v=min(candidates)
            pairs.append((i,v/intensity))
    selector={}
    for i,scale in pairs:
        selector.setdefault(i,scale)
    if len(selector)>=.85*len(small):
        center=median(selector.values())
        if sum(abs(math.log(v/center))<=.05 for v in selector.values())>=.85*len(small):
            return True
    return cosine(a,b)>=.995


out=[]
for qid,qr in q.items():
    a=ans[qid]; k=a["key"]; qs=qr["spectra"]; p=pred[qid]
    if len(p["ref_mass"])<4 or k not in p["ref_mass"] or not set(a["opponents"])&set(p["ref_mass"]):
        continue
    reduced={}
    removed=Counter()
    for key in p["ref_mass"]:
        reduced[key]=[]
        for r in ref[key]:
            if r["source"]==qs[0]["source"] or any(duplicate(s,r) for s in qs):
                continue
            if any(copy_like(s,r) for s in qs):
                removed[key]+=1
                continue
            reduced[key].append(r)
    scores={key:v for key in p["ref_mass"] if (v:=measured(key,qs,reduced)) is not None}
    mass=[key for key in p["ref_mass"] if key in scores]
    okay=k in scores and len(scores)>=4 and bool(set(a["opponents"])&set(scores))
    out.append(dict(id=qid,family=a["family"],query_source=qs[0]["source"],eligible=okay,
                    removed=sum(removed.values()),removed_true=removed[k],n=len(mass),
                    mass3=(mass.index(k)<3) if okay else None,
                    fragment3=(order(scores).index(k)<3) if okay else None,
                    fragment1=(order(scores)[0]==k) if okay else None))
put(OUT/"audit.json",out)
for fam in ["coumarin","amine","cephem","all"]:
    subset=[r for r in out if r["family"]==fam or fam=="all"]
    valid=[r for r in subset if r["eligible"]]
    print(fam,len(subset),len(valid),sum(r["mass3"] for r in valid),sum(r["fragment3"] for r in valid),
          sum(r["fragment1"] for r in valid),sum(r["removed_true"]>0 for r in subset))

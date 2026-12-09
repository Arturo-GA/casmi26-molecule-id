"""Evaluate combined evidence with held-out acquisition sources and structural families."""
from dataclasses import dataclass
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from features import HERE,ROOT,PANELS,FAMILIES,sha
from scaffold_sensitivity import family
from compare import rank,summarize


@dataclass
class Query:
    mid:str
    panel:str
    scaffold:str
    truth:str
    keys:list
    native:list
    ranks:np.ndarray
    features:np.ndarray
    null:np.ndarray
    label:int


def load_queries(output):
    freeze=json.loads((output/"feature_freeze.json").read_bytes())
    assert freeze["protocol"]==sha(HERE/"PROTOCOL.md")
    rng=np.random.default_rng(49013)
    groups={}
    for panel,(src,_) in PANELS.items():
        stamp=freeze["panels"][panel]
        out=output/f"{panel}_features.parquet"
        tokens=output/f"{panel}_lists.json"
        assert sha(out)==stamp["output"] and sha(tokens)==stamp["lists"]
        lists=json.loads(tokens.read_bytes())
        feats=pd.read_parquet(out)
        labels=pd.read_json(ROOT/src/"labels.json").set_index("molecule_id")
        group=[]
        for mid,g in feats.groupby("molecule_id",sort=True):
            keys=g.metric_key.tolist()
            truth=labels.at[mid,"truth_metric_key"]
            ranks=g.native_rank.to_numpy()
            prior=np.where(ranks>0,np.log(26/np.maximum(ranks,1)),0.)
            x=np.column_stack([prior,g[FAMILIES].to_numpy()])
            null=x.copy()
            for mask in (ranks==0,(ranks>0)&(ranks<=5),ranks>5):
                block=np.flatnonzero(mask)
                null[block,1:]=x[rng.permutation(block),1:]
            group.append(Query(mid,panel,family(labels.at[mid,"smiles"]),truth,keys,lists[mid],ranks,x,null,
                               keys.index(truth) if truth in keys else -1))
        groups[panel]=group
    return groups


def fit(training,cols,permuted=False):
    train=[q for q in training if q.label>=0]
    counts=pd.Series([q.panel for q in train]).value_counts().to_dict()
    if len(counts)!=2: raise ValueError("Fold lacks a training source")
    anchor=np.zeros(len(cols))
    anchor[0]=1
    data=[((q.null if permuted else q.features)[:,cols],q.label,1/(2*counts[q.panel])) for q in train]
    def objective(w):
        d=w-anchor
        value=.05*np.dot(d,d)
        grad=.10*d
        for x,label,weight in data:
            s=x@w
            normal=logsumexp(s)
            value+=weight*(normal-s[label])
            grad+=weight*(np.exp(s-normal)@x-x[label])
        return value,grad
    opt=minimize(objective,anchor,jac=True,bounds=[(0,None)]*len(cols),method="L-BFGS-B")
    if not opt.success: raise ValueError(opt.message)
    return opt.x,counts


def policy(q,utilities):
    final=q.native.copy()
    if not final: return final
    def winner(candidates):
        if not len(candidates): return None
        scores=utilities[candidates]
        best=candidates[np.isclose(scores,scores.max(),rtol=0,atol=1e-12)]
        return best[0] if len(best)==1 else None
    top=winner(np.flatnonzero((q.ranks>0)&(q.ranks<=5)))
    first=q.keys.index(final[0])
    if top is not None and utilities[top]>utilities[first]+1e-12:
        k=q.keys[top]
        final=[k]+[item for item in final if item!=k]
    add=winner(np.flatnonzero(q.ranks==0))
    if add is not None and (len(final)<25 or utilities[add]>utilities[q.keys.index(final[24])]+1e-12):
        if utilities[add]>0: final=final[:24]+[q.keys[add]]
    return final


def run(limit=10):
    assert limit in (10,25)
    output=HERE if limit==10 else HERE/"wide"
    groups=load_queries(output)
    rows=[]
    models={}
    for held,test in groups.items():
        heldfamilies={q.scaffold for q in test}
        training=[q for other,gg in groups.items() if other!=held for q in gg if q.scaffold not in heldfamilies]
        if set(q.truth for q in test)&set(q.truth for q in training): raise ValueError("Train/test identity overlap")
        indices=list(range(len(FAMILIES)+1))
        arms={"fixed":indices,"combined":indices,"permuted":indices,"fixed_permuted":indices}
        arms.update({f"only_{f}":[0,i] for i,f in enumerate(FAMILIES,1)})
        arms.update({f"without_{f}":[j for j in indices if j!=i] for i,f in enumerate(FAMILIES,1)})
        arms.update({f"fixed_only_{f}":[0,i] for i,f in enumerate(FAMILIES,1)})
        arms.update({f"fixed_without_{f}":[j for j in indices if j!=i] for i,f in enumerate(FAMILIES,1)})
        models[held]={}
        for arm,cols in arms.items():
            if arm.startswith("fixed"):
                weights=np.array([1]+[.7]*(len(cols)-1))
                counts={}
            else:
                weights,counts=fit(training,cols,arm=="permuted")
            models[held][arm]=dict(columns=[(["native"]+FAMILIES)[j] for j in cols],weights=weights.tolist(),used=counts,
                                   eligible_train=len(training),test_n=len(test))
            for q in test:
                new=policy(q,(q.null if arm.endswith("permuted") else q.features)[:,cols]@weights)
                old=rank(q.native,q.truth)
                final=rank(new,q.truth)
                rows.append(dict(panel=held,mid=q.mid,scaffold=q.scaffold,arm=arm,original_rank=old,final_rank=final,
                    insertions=int(new!=q.native),head_changed=new[:1]!=q.native[:1],tail_added=len(set(new)-set(q.native))>0,
                    truth_in_union=q.label>=0,candidate_count=len(q.keys)))
    pairs=pd.DataFrame(rows)
    pairs.to_csv(output/"paired.csv",index=False)
    report={}
    for (panel,arm),g in pairs.groupby(["panel","arm"]):
        base=summarize(g)
        base.update(heads_changed=int(g.head_changed.sum()),tail_additions=int(g.tail_added.sum()),
                    union_new=int((g.truth_in_union&g.original_rank.eq(0)).sum()),
                    heads_gained=int((g.final_rank.eq(1)&g.original_rank.ne(1)).sum()),
                    heads_lost=int((g.final_rank.ne(1)&g.original_rank.eq(1)).sum()))
        rr=1/g.final_rank.where(g.final_rank>0,np.inf)-1/g.original_rank.where(g.original_rank>0,np.inf)
        blocks=pd.DataFrame({"family":g.scaffold,"delta":rr}).groupby("family").delta.agg(["sum","size"]).to_numpy()
        draw=np.random.default_rng(49049).integers(len(blocks),size=(5000,len(blocks)))
        samples=blocks[draw].sum(axis=1)
        base["scaffold_ci95"]=np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()
        report.setdefault(panel,{})[arm]=base
    (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    (output/"folds.json").write_text(json.dumps(models,indent=2),encoding="utf8")
    for panel,v in report.items():
        print(panel,[(a,v[a]["rescued"],v[a]["lost"],round(v[a]["delta_mrr"],5)) for a in ("fixed","combined","permuted")],flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 10)

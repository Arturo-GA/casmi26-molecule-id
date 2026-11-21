"""Fit two confidence estimators, select their policies on calibration scaffolds, then lock and score."""
import itertools
import sys
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,OLD_CACHE,PREV,R80_CACHE,bucket,read,save,sha
from compare import ci,rank,reciprocal
from measurements import SIMPLE
from policy import adaptive,apply_action,simple

ARMS=("r84","tail","one_slot","two_scores","full")
MODELS=("two_scores","full")
CAPS=(.001,.005,.02,.05,1.)
PENALTIES=(1.,3.,8.)


def prepare_model(frame,lists,truth):
    part=frame[frame["query"].isin(truth.index)].copy()
    y=np.array([int(lists[q]["keys"][i]==truth[q]) for q,i in part[["query","slot"]].itertuples(index=False,name=None)])
    weights=np.ones(len(y))
    inputs=[c for c in part if c not in ("slot","query","valid")]
    trained={}
    for name,cols in [("two_scores",SIMPLE),("full",inputs)]:
        classifier=HistGradientBoostingClassifier(max_iter=130,learning_rate=.07,max_leaf_nodes=11,min_samples_leaf=65,
            l2_regularization=4.,max_bins=96,early_stopping=False,random_state=85021)
        classifier.fit(part[cols].astype(float),y,sample_weight=weights)
        trained[name]=dict(columns=cols,model=classifier)
    return trained,dict(rows=len(y),positives=int(y.sum()),fit_queries=int(part["query"].nunique()),features=len(inputs))


def predictions(trained,features):
    if features.empty:return {}
    f=features[["query","slot","valid"]].copy()
    for arm,x in trained.items():
        f[arm]=x["model"].predict_proba(features[x["columns"]].astype(float))[:,1]
    out={}
    for q,g in f.groupby("query",sort=False):
        assert np.array_equal(g.slot.to_numpy(),np.arange(len(g)))
        out[q]={c:g[c].to_numpy() for c in ("valid",*MODELS)}
    return out


def choose(arm,lst,pred,parameters):
    if not lst["eligible"]:return None
    n=lst["n"]
    assert len(lst["keys"])==n+1
    keys,new=lst["keys"][:n],lst["keys"][-1]
    if not new or new in keys or n<1:return None
    if arm=="r84":return (1,min(n,24))
    if arm in ("tail","one_slot"):return simple(keys,lst["score40_60"],arm=="one_slot")
    if pred is None:return None
    return adaptive(keys,new,pred[arm],pred["valid"],parameters["cap"],parameters["penalty"])


def score_one(lst,truth,action):
    original=lst["keys"][:lst["n"]]
    new=lst["keys"][-1] if lst["eligible"] else None
    arr=apply_action(original,new,action)
    assert len(arr)<=25 and (not original or original[0]==arr[0])
    return rank(arr,truth)


def calibrate(arm,lists,pred,truth):
    queries=list(truth.index)
    base=np.array([score_one(lists[q],truth[q],None) for q in queries])
    original=np.array([score_one(lists[q],truth[q],choose("r84",lists[q],None,None)) for q in queries])
    rescues=int(((base==0)&(original>0)).sum())
    rr0=reciprocal(base)
    trials=[]
    for cap,penalty in [(-1.,1.)]+list(itertools.product(CAPS,PENALTIES)):
        param=dict(cap=cap,penalty=penalty)
        actions=[choose(arm,lists[q],pred.get(q),param) for q in queries]
        ranks=np.array([score_one(lists[q],truth[q],a) for q,a in zip(queries,actions)])
        new=int(((ranks>0)&(base==0)).sum())
        trials.append(dict(**param,entries=new,losses=int(((ranks==0)&(base>0)).sum()),changes=sum(a is not None for a in actions),
                           worse=int((reciprocal(ranks)<rr0).sum()),delta=float((reciprocal(ranks)-rr0).mean()),meets=new>=.70*rescues))
    def priority(z):
        return (z["losses"]==0,-z["losses"],z["meets"],z["delta"] if z["meets"] else z["entries"],
                z["entries"] if z["meets"] else z["delta"],-z["worse"],-z["changes"])
    picked=max(trials,key=priority)
    return dict(cap=picked["cap"],penalty=picked["penalty"]),dict(r84_rescues=rescues,chosen=picked,grid=trials)


def lock_actions(label,lists,pred,params):
    by_q={}
    for q,lst in lists.items():
        row={}
        for arm in ARMS:
            a=choose(arm,lst,pred.get(q),params.get(arm))
            if a is not None:row[arm]=list(a)
        by_q[q]=row
    path=CACHE/(label+"_actions.json")
    save(path,dict(model_lock=sha(HERE/"model_lock.json"),by_query=by_q))
    return by_q,sha(path)


def scored(lists,actions,truth):
    rows=[]
    for t in truth.itertuples(index=False):
        q=t.query
        l=lists[q]
        base=l["keys"][:l["n"]]
        r=dict(query=q,scaffold=t.scaffold,source=t.source,baseline=rank(base,t.key),eligible=l["eligible"])
        for arm in ARMS:
            a=actions[q].get(arm)
            r[arm]=score_one(l,t.key,a)
            r["act_"+arm]=a is not None
        rows.append(r)
    return pd.DataFrame(rows)


def summary(frame):
    a=reciprocal(frame.baseline)
    old=(frame.baseline.eq(0)&frame.r84.gt(0))
    old_loss=(frame.baseline.gt(0)&frame.r84.eq(0))
    result=dict(n=len(frame),scaffolds=int(frame.scaffold.nunique()),baseline_mrr=float(a.mean()),
                baseline_top1=int((a==1).sum()),baseline_top25=int((a>0).sum()),r84_rescues=int(old.sum()),r84_losses=int(old_loss.sum()))
    for arm in ARMS:
        rr=reciprocal(frame[arm]);d=rr-a
        risk=int((frame["act_"+arm]&frame.baseline.gt(0)).sum())
        losses=int(((rr==0)&(a>0)).sum())
        upper=1. if risk==losses else float(beta.ppf(.95,losses+1,risk-losses))
        result[arm]=dict(mrr25=float(rr.mean()),delta=float(d.mean()),ci97_5=ci(d,frame.scaffold),changes=int(frame["act_"+arm].sum()),
            entered=int(((rr>0)&(a==0)).sum()),expelled=losses,retained_rescues=int((old&frame[arm].gt(0)).sum()),
            saved_old_losses=int((old_loss&frame[arm].gt(0)).sum()),new_evictions=int((~old_loss&frame.baseline.gt(0)&frame[arm].eq(0)).sum()),
            lower_inside=int(((rr>0)&(rr<a)).sum()),top1_lost=int(((a==1)&(rr!=1)).sum()),at_risk=risk,
            upper95_eviction_among_atrisk=upper,versus_r84=float((rr-reciprocal(frame.r84)).mean()))
    result["full_minus_two_scores"]=float((reciprocal(frame.full)-reciprocal(frame.two_scores)).mean())
    result["full_minus_two_ci97_5"]=ci(reciprocal(frame.full)-reciprocal(frame.two_scores),frame.scaffold)
    return result


def development_truth():
    # Membership of the 301 is already public in the preceding development trial.
    mids=set(pd.read_csv(PREV/"catalog_by_query.csv",usecols=["query"])["query"])
    context=pd.read_csv(R80_CACHE/"evaluation_only.csv")
    return context[context["query"].isin(mids)].copy()


def fit_and_evaluate():
    pins=read(HERE/"feature_lock.json");lists_pin=read(HERE/"list_lock.json");refs=read(HERE/"references.json")
    assert sha(CACHE/"reference_truth.csv")==refs["reference_truth"] and pins["code"]==sha(HERE/"measurements.py")
    datasets={}
    for name in ("reference","panel"):
        p=CACHE/(name+"_features.parquet");l=CACHE/(name+"_lists.json")
        assert sha(p)==pins["files"][name] and sha(l)==lists_pin[name]
        datasets[name]=(read(l),pd.read_parquet(p))
    ref,features=datasets["reference"]
    keys=pd.read_csv(CACHE/"reference_truth.csv")
    assert keys.groupby("scaffold").split.nunique().eq(1).all()
    fit=keys[keys.split.eq("fit")].set_index("query").key
    cal=keys[keys.split.eq("cal")].set_index("query").key
    trained,fit_info=prepare_model(features,ref,fit)
    pred={name:predictions(trained,f) for name,(_,f) in datasets.items()}
    params,grid={},{}
    for arm in MODELS:params[arm],grid[arm]=calibrate(arm,ref,pred["reference"],cal)
    models_path=CACHE/"confidence.joblib"
    joblib.dump(trained,models_path,compress=3)
    save(HERE/"model_lock.json",dict(model=sha(models_path),protocol=sha(HERE/"PROTOCOL.txt"),policy=sha(HERE/"policy.py"),
         experiment=sha(HERE/"experiment.py"),net=pins["net"],parameters=params,fit=fit_info,freeze=sha(HERE/"decision_freeze.json"),
         features={k:v["columns"] for k,v in trained.items()}))
    save(HERE/"calibration.json",grid)
    actions={}
    for name,(ls,_) in datasets.items():actions[name]=lock_actions(name,ls,pred[name],params)
    # The test cohort is first scored after both policies and output files are sealed.
    test=keys[keys.split.eq("test")].copy()
    test["source"]="enveda-180"
    dev=development_truth()
    results={}
    for n,name,t in [("external_test","reference",test),("catalog_development","panel",dev)]:
        ls=datasets[name][0];a,digest=actions[name]
        f=scored(ls,a,t)
        f.to_csv(HERE/(n+"_by_query.csv"),index=False,lineterminator="\n")
        results[n]=dict(all=summary(f),by_source={s:summary(g) for s,g in f.groupby("source")},actions_sha=digest)
        if name=="panel":
            expected=read(PREV/"r84_catalog_development.json")["all"]
            v=results[n]["all"]
            assert (v["r84_rescues"],v["r84_losses"],v["r84"]["lower_inside"])==(expected["genuine"]["entered25"],expected["genuine"]["dropped25"],7)
            assert abs(v["r84"]["mrr25"]-expected["genuine"]["mrr25"])<1e-10
    save(HERE/"results.json",results)
    print([(n,r["all"]["full"]) for n,r in results.items()],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        fit_and_evaluate()

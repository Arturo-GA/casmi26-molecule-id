"""Fit and freeze the promotion decision using only development scaffolds."""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import HERE,RESULTS,WORK,encode,read,save,sha
from search import FEATURES


def vector(event):
    return np.asarray([event["features"][name] for name in FEATURES],dtype=float)


def scores(frame,probability,threshold):
    y=frame.correct.to_numpy(bool)
    selected=probability>=threshold
    w=frame.weight.to_numpy()
    return dict(rows=len(frame),queries=int(frame["query"].nunique()),positives=int(y.sum()),negatives=int((~y).sum()),
                true_accepted=int((y&selected).sum()),false_accepted=int((~y&selected).sum()),
                true_blocked=int((y&~selected).sum()),false_blocked=int((~y&~selected).sum()),
                utility=float(w[y&selected].sum()-2*w[~y&selected].sum()))


def fit():
    panel=read(RESULTS/"panel.json")
    search=read(RESULTS/"independent_search.json")
    assert sha(WORK/"independent_events.json")==search["events"] and sha(WORK/"truth.csv")==panel["truth"]
    reserve=set(read(WORK/"reserve_indices.json"))
    # Restrict the label table immediately to the disjoint, preselected fit population.
    dev=pd.read_csv(WORK/"truth.csv").set_index("query").drop(index=sorted(reserve))
    assert dev.split.eq("development").all() and len(dev)==panel["development"]
    events=read(WORK/"independent_events.json")
    rows=[]
    vectors=[]
    for q,r in dev.iterrows():
        sample=[ev for ev in events[q].values() if ev["hit"]]
        for ev in sample:
            rows.append(dict(query=q,cal=int(encode("calibration",r.scaffold)[:2],16)<64,
                             weight=1/len(sample),correct=ev["key"]==r.key))
            vectors.append(vector(ev))
    frame=pd.DataFrame(rows)
    X=np.vstack(vectors)
    train=~frame.cal
    assert frame.loc[train,"correct"].nunique()==2 and frame.loc[~train,"correct"].nunique()==2
    scaler=StandardScaler().fit(X[train],sample_weight=frame.loc[train,"weight"])
    model=LogisticRegression(C=1.,max_iter=1000,random_state=94)
    model.fit(scaler.transform(X[train]),frame.loc[train,"correct"],sample_weight=frame.loc[train,"weight"])
    pred=model.predict_proba(scaler.transform(X))[:,1]
    options=[(i/20,scores(frame[~train],pred[~train],i/20)) for i in range(1,20)]
    threshold,cal=max(options,key=lambda option:(round(option[1]["utility"],12),-option[0]))
    freeze=dict(features=FEATURES,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]),threshold=threshold,fit=scores(frame[train],pred[train],threshold),
                calibration=cal,grid=[dict(threshold=t,**v) for t,v in options],
                dev_queries=len(dev),holdout_queries=len(reserve),fold_rule="first SHA256 byte R94|calibration|scaffold < 64",
                panel=sha(RESULTS/"panel.json"),search=search["events"],code=sha(HERE/"fit.py"),protocol=panel["protocol"])
    np.testing.assert_allclose(probabilities(X,freeze),pred,rtol=1e-12)
    save(RESULTS/"model.json",freeze)
    print("Umbral sellado",threshold,"ajuste",freeze["fit"],"calibración",cal,flush=True)


def probabilities(x,model):
    z=(x-np.asarray(model["mean"]))/np.asarray(model["scale"])
    return 1/(1+np.exp(-np.clip(z@np.asarray(model["coef"])+model["intercept"],-700,700)))


def predict(stage):
    freeze=read(RESULTS/"model.json")
    reserve=read(WORK/"reserve_indices.json")
    receipt=read(RESULTS/f"{stage}_search.json")
    raw=WORK/f"{stage}_events.json"
    assert sha(raw)==receipt["events"]
    set_events=read(raw)
    predictions={}
    for q in sorted(reserve):
        outcomes={}
        for mode,event in set_events[q].items():
            if event["hit"]:
                prob=float(probabilities(vector(event),freeze))
                outcomes[mode]=dict(smiles=event["smiles"],key=event["key"],prob=prob,cosine=event["features"]["cosine"],
                         native=True,model=bool(prob>=freeze["threshold"]),strict=event["features"]["cosine"]>=.90,
                         copy=event["copy_of_query"],reference=event["reference"])
            else:
                outcomes[mode]=dict(native=False,model=False,strict=False)
        predictions[q]=outcomes
    dest=WORK/f"{stage}_policy.json"
    save(dest,predictions)
    save(RESULTS/f"{stage}_policy_lock.json",dict(queries=len(predictions),predictions=sha(dest),model=sha(RESULTS/"model.json"),
          raw=receipt["events"],code=sha(HERE/"fit.py"),features=FEATURES))
    print("Decisiones selladas",stage,len(predictions),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["fit","independent","dual"])
    args=p.parse_args()
    fit() if args.step=="fit" else predict(args.step)

"""Apply the frozen decision to the actual locked V589 lists and the exact R84 nominees."""
import os
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,OLD_CACHE,PREV,R80,R80_CACHE,bucket,read,save,sha
from compare import identity
from controls_compare import endpoints
from experiment import lock_actions,predictions,scored,summary
from features import fingerprint
from measurements import features_for
from protected import model
from shortlists import normalized_readouts,projected,queries


def run_v589(base_path):
    freeze=read(HERE/"decision_freeze.json")
    model_lock=read(HERE/"model_lock.json")
    for f in ("policy.py","measurements.py","experiment.py","v589.py"):
        assert sha(HERE/f)==freeze["files"][f]
    assert sha(CACHE/"confidence.joblib")==model_lock["model"] and model_lock["freeze"]==sha(HERE/"decision_freeze.json")
    b=read(base_path.parent/"r80_lock.json");expected=read(R80/"build.json")
    assert b["status"]=="BASELINE_LOCKED" and b["prediction_sha"]==sha(base_path)
    assert all(b[k]==expected[k] for k in ("protocol","observed","mask_sha")) and b["source"]==expected["source_sha"]
    packet=read(OLD_CACHE/"r84_actions.json")
    assert packet["base"]==sha(base_path) and packet["sources"]==read(PREV/"r84_freeze.json")["sources"]
    base={q:[s.strip() for s in seq.split(";") if s.strip()] for q,seq in
          pd.read_csv(base_path,dtype=str,keep_default_na=False).set_index("molecule_id").smiles.items()}
    assert len(base)==500 and all(1<=len(v)<=25 for v in base.values())
    scans=queries(R80_CACHE/"queries.parquet")
    active={q:a["genuine"] for q,a in packet["actions"].items() if a.get("genuine")}
    unique=sorted({s for q,v in active.items() for s in base[q]+[v] if fingerprint(s) is not None})
    index={s:i for i,s in enumerate(unique)}
    weights,_=model()
    factors=normalized_readouts(unique,weights)
    ls={}
    for q,old in base.items():
        keys=list(map(identity,old));row=dict(n=len(old),keys=keys,smiles=list(old),eligible=False)
        if q in active:
            s=active[q];k=identity(s);assert k and k not in keys
            items=old+[s];keep=[i for i,sm in enumerate(items) if sm in index]
            spec=endpoints(scans[q])
            assert spec is not None
            mat=np.full((len(items),2),np.nan)
            mat[keep]=projected(factors,[index[items[i]] for i in keep],weights,spec)
            row.update(keys=keys+[k],smiles=items,eligible=True,score40_60=mat.tolist())
        ls[q]=row
    learner=joblib.load(CACHE/"confidence.joblib")
    f=features_for(ls,scans)
    p=predictions(learner,f)
    a,digest=lock_actions("v589",ls,p,model_lock["parameters"])
    panel=read(R80/"panel.json")
    assert sha(R80_CACHE/"evaluation_only.csv")==panel["truth"]
    truth=pd.read_csv(R80_CACHE/"evaluation_only.csv")
    frame=scored(ls,a,truth)
    cut=truth.set_index("query")
    frame["reserve"]=[not cut.at[q,"known_prior_scaffold"] and bucket("R80|reserve",int(cut.at[q,"scaffold"]))<128 for q in frame["query"]]
    assert len(frame)==500 and frame.reserve.sum()==199
    report=dict(all=summary(frame),reserve=summary(frame[frame.reserve]),development=summary(frame[~frame.reserve]),
                reserve_by_source={s:summary(g) for s,g in frame[frame.reserve].groupby("source")},baseline=sha(base_path),
                blind_actions=digest,r84_active=len(active),model=sha(CACHE/"confidence.joblib"),competition_score=False)
    h=report["reserve"];v=h["full"]
    report["meets_criteria"]=bool(h["r84_rescues"]>0 and v["entered"]>=.7*h["r84_rescues"] and v["expelled"]==0 and
        v["top1_lost"]==0 and v["delta"]>0 and report["reserve_by_source"]["enveda-np-examples"]["full"]["delta"]>=0)
    frame.to_csv(HERE/"v589_by_query.csv",index=False,lineterminator="\n")
    save(HERE/"v589_results.json",report)


def follow():
    from dossier import write_report
    path=R80_CACHE/"remote_v1/r80_blind_rankings.csv"
    save(HERE/"follow.json",dict(phase="ESPERANDO_V589",pid=os.getpid()))
    while not (path.exists() and (path.parent/"r80_lock.json").exists() and (OLD_CACHE/"r84_actions.json").exists()):
        state=read(R80/"state.json")["phase"]
        if state in {"ERROR","CANCELLED","CANCELED","FOLLOWUP_ERROR"} and not path.exists():
            save(HERE/"follow.json",dict(phase="V589_REQUIERE_RECUPERACION",baseline=state,pid=os.getpid()))
            write_report();return
        time.sleep(55)
    try:
        with threadpool_limits(limits=1):run_v589(path)
    except Exception as exc:
        save(HERE/"follow.json",dict(phase="ERROR_LOCAL",detail=repr(exc),pid=os.getpid()))
        raise
    save(HERE/"follow.json",dict(phase="EVALUADO",pid=os.getpid()))
    write_report()


if __name__=="__main__":
    follow()

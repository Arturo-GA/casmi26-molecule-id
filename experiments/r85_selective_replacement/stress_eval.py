"""Run the frozen policy and its fixed-slot variant in a prospectively defined risk sample."""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,read,save,sha
from catalog_trial import candidate_sets
from compare import ADDUCT_MASS,ci,matched_donors,rank,reciprocal
from controls_compare import endpoints
from experiment import lock_actions,predictions,scored,summary
from features import condition_pair
from measurements import features_for
from policy import apply_action
from protected import model
from shortlists import normalized_readouts,projected,queries,short


def direct_stats(frame):
    base=reciprocal(frame.baseline);rr=reciprocal(frame.fixed_slot);risk=int((frame.act_full&frame.baseline.gt(0)).sum())
    dropped=int(((rr==0)&(base>0)).sum());d=rr-base
    assert not ((rr>0)&(rr<base)).any()
    assert np.array_equal(frame.full.gt(0),frame.fixed_slot.gt(0))
    return dict(mrr25=float(rr.mean()),delta=float(d.mean()),ci97_5=ci(d,frame.scaffold),entered=int(((rr>0)&(base==0)).sum()),
                expelled=dropped,lower_inside=0,changes=int(frame.act_full.sum()),at_risk=risk,
                upper95_eviction_among_atrisk=1. if risk==dropped else float(beta.ppf(.95,dropped+1,risk-dropped)))


def fixed_evaluation(lists,actions,truth,frame):
    ordered=truth.set_index("query").key
    ranks=[]
    for q in frame["query"]:
        row=lists[q];old=row["keys"][:row["n"]]
        a=actions[q].get("full")
        modified=apply_action(old,row["keys"][-1],(a[1],a[1])) if a is not None else old
        ranks.append(rank(modified,ordered[q]))
    frame["fixed_slot"]=ranks
    return direct_stats(frame)


def run():
    panel=read(HERE/"stress_panel.json")
    freeze=read(HERE/"stress_freeze.json")
    assert all(sha(HERE/f)==val for f,val in freeze["files"].items())
    assert sha(CACHE/"stress_queries.parquet")==panel["queries"] and sha(HERE/"model_lock.json")==panel["model_lock"]
    cfg=read(HERE/"model_lock.json")
    assert sha(CACHE/"confidence.joblib")==cfg["model"]
    obs=queries(CACHE/"stress_queries.parquet")
    pairs={q:p for q,rs in obs.items() if (p:=condition_pair(rs)) is not None}
    mass={q:(pairs[q][0]-ADDUCT_MASS["[M+H]+"] if q in pairs else float(np.median(
          [r["precursor_mz"]-ADDUCT_MASS[r["adduct"]] for r in rs]))) for q,rs in obs.items()}
    donors=matched_donors(pairs,{q:"enveda-180" for q in obs})
    candidates,key=candidate_sets(mass)
    structures=sorted({s for q in pairs for s in candidates[q]})
    idx={s:i for i,s in enumerate(structures)}
    w,_=model();latent=normalized_readouts(structures,w)
    ls={}
    for q,items in candidates.items():
        if q in pairs and items:
            mat=projected(latent,[idx[s] for s in items],w,endpoints(obs[q]))
            row=short(items,[key(s) for s in items],mat,mass[q])
            row["eligible"]=row["eligible"] and q in donors
        else:
            row=dict(smiles=items[:25],keys=[key(s) for s in items[:25]],n=min(25,len(items)),eligible=False,proposal=None)
        ls[q]=row
    save(CACHE/"stress_lists.json",ls)
    del latent
    f=features_for(ls,obs)
    f.to_parquet(CACHE/"stress_features.parquet",index=False,compression="zstd")
    learner=joblib.load(CACHE/"confidence.joblib")
    a,digest=lock_actions("stress",ls,predictions(learner,f),cfg["parameters"])
    fixed={q:([actions["full"][1]]*2 if "full" in actions else None) for q,actions in a.items()}
    file=CACHE/"stress_fixed_actions.json";save(file,fixed)
    assert sha(CACHE/"stress_truth.csv")==panel["truth"]
    truth=pd.read_csv(CACHE/"stress_truth.csv")
    frame=scored(ls,a,truth).merge(truth[["query","selection_rank","sampling_stratum"]],on="query",validate="one_to_one")
    fixed_evaluation(ls,a,truth,frame)
    assert frame.scaffold.nunique()==len(frame)
    def group(g):
        v=summary(g);v["fixed_slot"]=direct_stats(g)
        return v
    report=dict(all=group(frame),by_design={s:group(g) for s,g in frame.groupby("sampling_stratum")},
                selection_rank_changed=int(frame.baseline.ne(frame.selection_rank.where(frame.selection_rank.le(25),0)).sum()),
                actions=digest,fixed_actions=sha(file),model=cfg["model"],representative=False)
    frame.to_csv(HERE/"stress_by_query.csv",index=False,lineterminator="\n")
    save(HERE/"stress_results.json",report)
    print(len(frame),report["all"]["full"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):run()

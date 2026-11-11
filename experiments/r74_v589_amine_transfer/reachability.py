"""R74b: theoretical reach of amine oxygen relocation from every ranked V589 structure."""
import sys
from pathlib import Path
from functools import lru_cache
from collections import Counter
local=Path(__file__).resolve().parent
sys.path.insert(0,str(local.parent/"r73_amine_analogs"))
from shared import *
import pandas as pd
work=local/"run"
key=lru_cache(None)(metric_key)


@lru_cache(None)
def possible(s):
    m=bare(s)
    if m is None:return {}
    result={}
    for core in oxide_cores(m)|hydroxyl_cores(m):
        vv=variants("amine",core)
        if set(vv.values())!=set(CLASSES):continue
        kk={key(sm) for sm in vv} - {None}
        if len(kk)>=4 and key(s) in kk:result[core]=sorted(kk)
    return result


def enumerate_only():
    c=read(work/"control_lock.json")
    assert sha(work/"submission.csv")==c["sha256"]
    queries=pd.read_parquet(work/"input/mass-spectra/test.parquet")
    lib=pd.read_parquet(work/"frozen_candidate_evidence.parquet").groupby("molecule_id").library_max.max()
    cases={}
    for mid,joined in pd.read_csv(work/"submission.csv",dtype=str).itertuples(index=False):
        ss=joined.split(";");q=queries[queries.molecule_id==mid]
        pre=q.loc[(q.adduct=="[M+H]+")&(q.ionization_mode=="positive"),"precursor_mz"]
        protected=bool(mid in c["external_hits"] or lib[mid]>=.90)
        ear={}
        for i,s in enumerate(ss,1):
            m=bare(s)
            if not len(pre) or m is None or not (abs(pre/(desc.CalcExactMolWt(m)+PROTON)-1)<=1e-5).any():continue
            for v in possible(s).values():
                for k in v:ear.setdefault(k,i)
        cases[mid]=dict(protected=protected,base=[key(s) for s in ss],earliest=ear)
    put(work/"reachability_candidates.json",cases)
    put(work/"reachability_lock.json",dict(utc=utc(),control=c["sha256"],candidates=sha(work/"reachability_candidates.json"),code=sha(Path(__file__)),
        design="Enumerate all eligible cores from top 25, before label join. One hypothetical insertion at rank 3; retention of protected lists. Upper bound only."))


def evaluate_reach():
    lock=read(work/"reachability_lock.json")
    assert lock["candidates"]==sha(work/"reachability_candidates.json") and lock["control"]==sha(work/"submission.csv")
    cases=read(work/"reachability_candidates.json")
    hist=ROOT/"experiments/r69_fresh_mass_confirmation"
    assert read(hist/"evaluation_v1/EVALUATION_FREEZE.json")["status"]=="COMPLETE_SINGLE_PREINSCRIBED_EVALUATION"
    rr=[]
    for r in read(hist/"panel/curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json")["cases"]:
        c=cases[r["case_id"]];k=r["key"]
        rk=c["base"].index(k)+1 if k in c["base"] else 0
        rr.append(dict(mid=r["case_id"],rank=rk,protected=c["protected"],true_earliest=c["earliest"].get(k,0),
                       any_earliest=min(c["earliest"].values(),default=0),variants=len(c["earliest"]),withdrawn=r["structure_withdrawn"]))
    summary={}
    for name,sel in [("all",rr),("unprotected",[x for x in rr if not x["protected"]]),("withdrawn",[x for x in rr if x["withdrawn"]])]:
        sub={}
        for window in (5,25):
            possible_improve=[x for x in sel if not (1<=x["rank"]<=3) and 0<x["true_earliest"]<=window]
            sub[str(window)]=dict(queries_with_any_anchor=sum(0<x["any_earliest"]<=window for x in sel),
                 true_can_enter_top3=len(possible_improve),from_outside_top25=sum(x["rank"]==0 for x in possible_improve),
                 maximum_net_mrr_rank3=sum(1/3-(1/x["rank"] if x["rank"] else 0) for x in possible_improve)/len(sel))
        summary[name]=dict(n=len(sel),not_in_top3=sum(not (1<=x["rank"]<=3) for x in sel),windows=sub)
    put(work/"reachability_results.json",dict(summary=summary,rows=rr))
    print(summary)


if __name__=="__main__":
    {"freeze":enumerate_only,"evaluate":evaluate_reach}[sys.argv[1]]()

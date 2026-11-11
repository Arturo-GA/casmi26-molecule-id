import os
import sys
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/"r74_v589_amine_transfer"
sys.path[:0]=[str(HERE.parent/"r73_amine_analogs"),str(PRE)]
from shared import *
import pandas as pd
import numpy as np
from replay import PUBLIC,MODULES
LOCAL=Path(__file__).resolve().parent
O=LOCAL/"output";O.mkdir(exist_ok=True)
W=PRE/"run"
key=lru_cache(None)(metric_key)


def rank():
    ctl=read(W/"control_lock.json")
    assert ctl["sha256"]==sha(W/"submission.csv")
    rb=read(W/"reachability_candidates.json")
    assert sha(W/"reachability_candidates.json")==read(W/"reachability_lock.json")["candidates"]
    base=pd.read_csv(W/"submission.csv",dtype=str);qtab=pd.read_parquet(W/"input/mass-spectra/test.parquet")
    new={};batch=[];orders={}
    for mid,st in base.itertuples(index=False):
        order=st.split(";");orders[mid]=order
        if rb[mid]["protected"]:continue
        rows=qtab[(qtab.molecule_id==mid)&(qtab.adduct=="[M+H]+")&(qtab.ionization_mode=="positive")]
        original={key(s):s for s in order};gen={}
        for s in order[:5]:
            m=bare(s)
            if m is None or not (abs(rows.precursor_mz/(desc.CalcExactMolWt(m)+PROTON)-1)<=1e-5).any():continue
            for core in sorted(oxide_cores(m)|hydroxyl_cores(m)):
                vs=variants("amine",core)
                kk={key(sm):sm for sm in sorted(vs) if key(sm)}
                if set(vs.values())==set(CLASSES) and len(kk)>=4 and key(s) in kk:gen.update(kk)
        assert set(gen)=={k for k,i in rb[mid]["earliest"].items() if i<=5}
        extra={k:s for k,s in gen.items() if k not in original}
        if not extra:continue
        assert len(order)==25
        new[mid]=extra
        for i,(k,s) in enumerate([*original.items(),*sorted(extra.items())],1):
            batch.append(dict(molecule_id=mid,smiles=s,metric_key=k,baseline_rank=i,processed=True))
    pd.DataFrame(batch).to_parquet(O/"evidence.parquet",index=False)
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        sys.path.append(str(Path.home()/"Documents/Codex/2026-10-04/https-github-com-arturo-ga-https/work/rsna-active/.venv/Lib/site-packages"))
    ns=(MODULES/"neural_scores.py").read_text(encoding="utf8")
    scope={"__name__":"local_model"};exec(ns.replace("torch.set_num_threads(4)","torch.set_num_threads(1)"),scope)
    audit={};components=[]
    for name,model in [("public",PUBLIC),("v80",W/"v80")]:
        assert sha(model/"final_model.pt")==ctl[name]
        out=O/(name+".parquet")
        scope["score"](model,"final_model.pt",O/"evidence.parquet",W/"effective_query_spectra.parquet",out,"cpu")
        data=pd.read_parquet(out)
        assert data.neural_ok.all() and np.isfinite(data.neural_score).all()
        s=data.set_index(["molecule_id","metric_key"]).neural_score; g=s.groupby(level=0)
        components.append((s-g.transform("mean"))/g.transform(lambda x:x.std(ddof=0)).clip(lower=1e-6))
    score=.5*components[0]+.5*components[1]
    changed={}
    for mid,extra in new.items():
        order=orders[mid];ss=score.loc[mid].to_dict()
        ranked=sorted(extra,key=lambda k:(-ss[k],digest("R75-tie"+k)))
        k=ranked[0];margin=float(ss[k]-ss[key(order[24])]);insert=margin>=.25
        audit[mid]=dict(ranked=ranked,margin=margin,insert=insert,displaced=key(order[24]))
        if insert:
            values=order[:24]+[extra[k]]
            assert len(set(map(key,values)))==25
            changed[mid]=";".join(values)
    out=base.copy();out["smiles"]=[changed.get(mid,st) for mid,st in base.itertuples(index=False)]
    out.to_csv(O/"treatment.csv",index=False)
    put(O/"lock.json",dict(utc=utc(),baseline=ctl["sha256"],new=sha(O/"treatment.csv"),plan=sha(LOCAL/"PROTOCOL.txt"),code=sha(Path(__file__)),audit=audit))
    print("R75 locked",len(changed),"changes across",len(new),"eligible queries")


def evaluate():
    lock=read(O/"lock.json")
    assert lock["baseline"]==sha(W/"submission.csv") and lock["new"]==sha(O/"treatment.csv") and lock["code"]==sha(Path(__file__))
    hist=ROOT/"experiments/r69_fresh_mass_confirmation"
    assert read(hist/"evaluation_v1/EVALUATION_FREEZE.json")["status"]=="COMPLETE_SINGLE_PREINSCRIBED_EVALUATION"
    truth={r["case_id"]:r["key"] for r in read(hist/"panel/curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json")["cases"]}
    files=[pd.read_csv(f,dtype=str).set_index("molecule_id").smiles.to_dict() for f in (W/"submission.csv",O/"treatment.csv")]
    rows=[]
    for mid,k in truth.items():
        lists=[[key(s) for s in v[mid].split(";")] for v in files]
        assert lists[0][:24]==lists[1][:24]
        ranks=[v.index(k)+1 if k in v else 0 for v in lists]
        extras=lock["audit"].get(mid,{}).get("ranked",[])
        rows.append(dict(query=mid,base=ranks[0],new=ranks[1],n_novel=len(extras),truth_rank_novel=extras.index(k)+1 if k in extras else 0))
    res={}
    for f in ("base","new"):
        v=[r[f] for r in rows];res[f]=dict(mrr=float(np.mean([1/i if i else 0 for i in v])),top25=sum(i>0 for i in v),top3=sum(0<i<=3 for i in v))
    res.update(cases=rows,changes=sum(x["insert"] for x in lock["audit"].values()),gains=sum(not r["base"] and r["new"]>0 for r in rows),
               losses=sum(not r["new"] and r["base"]>0 for r in rows))
    put(O/"results.json",res);print({k:v for k,v in res.items() if k!="cases"},[(r["truth_rank_novel"],r["n_novel"]) for r in rows if r["truth_rank_novel"]])


if __name__=="__main__":{"rank":rank,"evaluate":evaluate}[sys.argv[1]]()

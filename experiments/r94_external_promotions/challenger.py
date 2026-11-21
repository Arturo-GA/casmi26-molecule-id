"""Exploratory incumbent-aware decision, trained on archived real V589 rankings only."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import EXP,HERE,RESULTS,ROOT,WORK,read,save,sha
from evaluate import changed,ranksum
from fit import probabilities,vector
from search import fingerprint,key_reader,peaks,reference_bank,search_one,summarize
from withdrawal import aliases_for

HIST=ROOT/".cache/r80_polarity"
ORIG=HIST/"recovery_v1/original"
BANKS=("independent","dual")
RANKS=("main_rank","prefusion_rank","engine2_rank","pubchem_rank")
SCORES=("ice","gl","public","v80")
COLS=["spectral_log_odds","previous_reciprocal_rank","library_max","core_has_candidate"]+[f"{c}_rank_gap" for c in RANKS]
for field in SCORES:
    COLS.extend([field+"_score_gap",field+"_available"])


def history_search(stage):
    ref=read(EXP/"r80_v589_polarity/panel.json")
    assert sha(HIST/"queries.parquet")==ref["queries"] and sha(HIST/"evaluation_only.csv")==ref["truth"]
    spec=pd.read_parquet(HIST/"queries.parquet")
    t=pd.read_csv(HIST/"evaluation_only.csv").set_index("query")
    masks=aliases_for(t.key)
    views=defaultdict(list)
    fps=set()
    for r in spec.sort_values(["molecule_id","spectrum_id"]).itertuples():
        m,i=peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        fps.update((fingerprint(m,i),fingerprint(*peaks(r.ms2_mzs,r.ms2_normalized_intensities))))
        views[r.molecule_id].append((float(r.precursor_mz),1 if r.ionization_mode=="positive" else -1,m,i,r.adduct))
    key=key_reader()
    bank,prec,dups=reference_bank(stage,np.sort(spec.precursor_mz.unique()),fps,key)
    out={}
    for q,x in views.items():
        options,_=search_one(x,bank,prec,key)
        out[q]={mode:summarize(options,ban,len(x),dups) for mode,ban in (("open",set()),("withdrawn",set(masks[q])))}
    dest=WORK/f"history_{stage}.json"
    save(dest,out)
    save(RESULTS/f"history_{stage}.json",dict(identities=len(out),events=sha(dest),panel=sha(EXP/"r80_v589_polarity/panel.json"),
          protocol=sha(HERE/"COMPARACION_LIDER.txt"),search=sha(HERE/"search.py")))
    print("R80 histórico",stage,len(out),sum(e["open"]["hit"] for e in out.values()),flush=True)


def evidence(folder):
    raw=pd.read_parquet(folder/"frozen_candidate_evidence.parquet")
    count=len(raw)
    assert raw[["molecule_id","smiles"]].duplicated().sum()==0
    for file,name in [("neural_public.parquet","public"),("neural_ours.parquet","v80")]:
        cols=["molecule_id","smiles","metric_key","neural_score","neural_ok"]
        neural=pd.read_parquet(folder/file,columns=cols)
        assert neural.neural_ok.all()
        raw=raw.merge(neural[cols[:3]+["neural_score"]].rename(columns={"neural_score":name}),on=cols[:3],validate="one_to_one")
        assert len(raw)==count
    conf=raw.groupby("molecule_id",sort=False).library_max.first().to_dict()
    raw["metric_key"]=raw.metric_key.astype(str)
    for name in SCORES:
        z=pd.to_numeric(raw[name],errors="coerce").replace([np.inf,-np.inf],np.nan)
        grp=z.groupby(raw.molecule_id)
        raw[name]=(z-grp.transform("mean"))/grp.transform("std",ddof=0).replace(0.,1.)
    raw=raw.sort_values("baseline_rank").drop_duplicates(["molecule_id","metric_key"])
    return {q:g.set_index("metric_key").to_dict("index") for q,g in raw.groupby("molecule_id")},conf


def rank_score(rec,field):
    x=rec.get(field,None)
    return 1./x if x is not None and np.isfinite(x) and x>=1 else 0.


def features(keys,candidate,calibrated,query_evidence,confidence):
    lead=query_evidence.get(keys[0],{})
    inc=query_evidence.get(candidate,{})
    z=float(np.clip(calibrated,1e-6,1-1e-6))
    pos=1/(keys.index(candidate)+1) if candidate in keys else 0.
    values=[np.log(z/(1-z)),pos,float(confidence) if np.isfinite(confidence) else 0.,float(bool(inc))]
    values += [rank_score(inc,k)-rank_score(lead,k) for k in RANKS]
    for field in SCORES:
        a,b=inc.get(field,np.nan),lead.get(field,np.nan)
        ok=np.isfinite(a) and np.isfinite(b)
        values.extend([float(a-b) if ok else 0.,float(ok)])
    assert len(values)==len(COLS) and np.isfinite(values).all()
    return np.array(values)


def fit():
    protocol=sha(HERE/"COMPARACION_LIDER.txt")
    recovery=read(EXP/"r80_v589_polarity/recovery_v1.json")
    assert sha(ORIG/"submission.csv")==recovery["baseline_before_external"]
    model=read(RESULTS/"model.json")
    historic=pd.read_csv(HIST/"evaluation_only.csv").set_index("query")
    oldbase=pd.read_csv(ORIG/"submission.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
    evi,conf=evidence(ORIG)
    key=key_reader()
    samples=[]
    labels=[]
    ids=[]
    for stage in BANKS:
        src=WORK/f"history_{stage}.json"
        receipt=read(RESULTS/f"history_{stage}.json")
        assert receipt["protocol"]==protocol and receipt["events"]==sha(src)
        events=read(src)
        for q,seq in oldbase.items():
            oldseq=seq.split(";")
            keys=[key(s) for s in oldseq]
            target=historic.at[q,"key"]
            def value(r):
                return next((1/i for i,k in enumerate(r,1) if k==target),0.)
            for evt in events[q].values():
                if not evt["hit"] or evt["copy_of_query"] or conf[q]>=.90 or keys[0]==evt["key"]:
                    continue
                value_ext=float(probabilities(vector(evt),model))
                samples.append(features(keys,evt["key"],value_ext,evi[q],conf[q]))
                newseq=([evt["smiles"]]+[s for s in oldseq if s!=evt["smiles"]])[:25]
                labels.append(value([key(s) for s in newseq])-value(keys))
                ids.append(q)
    X=np.vstack(samples)
    y=np.array(labels)
    counts=pd.Series(ids).value_counts()
    weights=np.array([1/counts[k] for k in ids])
    scaler=StandardScaler().fit(X,sample_weight=weights)
    reg=Ridge(alpha=10.).fit(scaler.transform(X),y,sample_weight=weights)
    components=dict(columns=COLS,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
        coef=reg.coef_.tolist(),intercept=float(reg.intercept_),alpha=10,threshold=0.,n=len(y),identities=len(counts),
        gains=int((y>0).sum()),losses=int((y<0).sum()),ties=int((y==0).sum()),
        independent_gain_queries=len(set(q for q,v in zip(ids,y) if v>0)),independent_loss_queries=len(set(q for q,v in zip(ids,y) if v<0)),
        protocol=protocol,program=sha(HERE/"challenger.py"),external_model=sha(RESULTS/"model.json"),
        files={name:sha(ORIG/name) for name in ("submission.csv","frozen_candidate_evidence.parquet","neural_ours.parquet","neural_public.parquet")})
    np.testing.assert_allclose(predict_delta(X,components),reg.predict(scaler.transform(X)),atol=1e-11)
    path=RESULTS/"challenger_model.json"
    if path.exists():
        assert components==read(path)
    else:
        save(path,components)
    lock=RESULTS/"challenger_freeze.json"
    if not lock.exists():
        raw_in_workspace=any(WORK.glob("remote_v*/r94_base.csv"))
        save(lock,dict(model=sha(path),utc=datetime.now(timezone.utc).isoformat(),new_core_already_in_workspace=raw_in_workspace,
             native_state=read(RESULTS/"core_state.json"),standalone_spectral_results_known=True))
    print("Modelo frente al líder sellado",len(y),len(counts),"informativas +",components["independent_gain_queries"],"-",components["independent_loss_queries"],flush=True)


def predict_delta(features,model):
    return ((features-np.asarray(model["mean"]))/np.asarray(model["scale"]))@np.asarray(model["coef"])+model["intercept"]


def fetch_inputs():
    from kaggle.api.kaggle_api_extended import KaggleApi
    from cloud import fetch
    core=read(RESULTS/"core_receipt.json")
    folder=WORK/f"remote_v{core['version']}"
    required=("neural_public.parquet","neural_ours.parquet")
    published=set(read(folder/"output_names.json"))
    assert set(required)<=published
    api=KaggleApi()
    api.authenticate()
    for name in required:
        if not (folder/name).exists():
            fetch(api,core["ref"],core["version"],name,folder)


def predict():
    mdl=read(RESULTS/"challenger_model.json")
    lock=read(RESULTS/"challenger_freeze.json")
    assert lock["model"]==sha(RESULTS/"challenger_model.json") and not lock["new_core_already_in_workspace"]
    base_lock=read(RESULTS/"core_receipt.json")
    folder=WORK/f"remote_v{base_lock['version']}"
    assert sha(folder/"r94_base.csv")==base_lock["base"]
    base=pd.read_csv(folder/"r94_base.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
    key=key_reader()
    ev,confidence=evidence(folder)
    out={}
    for stage in BANKS:
        policies=read(WORK/f"{stage}_policy.json")
        out[stage]={}
        for q,v in base.items():
            seq=v.split(";")
            keys=[key(s) for s in seq]
            by_mode={}
            for mode,event in policies[q].items():
                a=dict(event)
                possible=bool(a["native"] and confidence[q]<.90 and a["key"]!=keys[0])
                delta=float(predict_delta(features(keys,a["key"],a["prob"],ev[q],confidence[q]),mdl)) if possible else None
                a["paired"]=bool(a["native"] and (delta is None or delta>=0.))
                new=changed(seq,a,"paired",confidence[q])
                by_mode[mode]=dict(active=possible,delta=delta,allow=a["paired"],keys=[key(s) for s in new])
            out[stage][q]=by_mode
    path=WORK/"challenger_predictions.json"
    save(path,out)
    save(RESULTS/"challenger_predictions_lock.json",dict(predictions=sha(path),model=lock["model"],base=base_lock["base"],
        new_inputs={n:sha(folder/n) for n in ("frozen_candidate_evidence.parquet","neural_public.parquet","neural_ours.parquet")}))


def score():
    path=WORK/"challenger_predictions.json"
    assert sha(path)==read(RESULTS/"challenger_predictions_lock.json")["predictions"]
    data=read(path)
    f=RESULTS/"puestos_por_consulta.csv"
    assert sha(f)==read(RESULTS/"metrics.json")["per_query"]
    frame=pd.read_csv(f)
    def decision(t):
        d=data[t.stage][t.query][t.mode]
        return next((i for i,k in enumerate(d["keys"],1) if k==t.key),0),d["allow"],d["delta"]
    values=[decision(t) for t in frame.itertuples()]
    for i,field in enumerate(("paired","paired_allow","estimated_gain")):
        frame[field]=[v[i] for v in values]
    dest=RESULTS/"comparacion_lider_por_consulta.csv"
    frame.to_csv(dest,index=False,lineterminator="\n")
    res={}
    for (stage,mode),g in frame.groupby(["stage","mode"]):
        def stats(group):
            v=group.copy()
            v["model"]=v.paired
            return ranksum(v)["model"]
        res.setdefault(stage,{})[mode]=dict(all=stats(g),sources={s:stats(v) for s,v in g.groupby("source")},
             interventions=int((g.native!=g.paired).sum()),vetoes=int((g.native_changed&~g.paired_allow).sum()),
             vetoes_true=int((g.native_changed&~g.paired_allow&g.candidate_correct).sum()))
    save(RESULTS/"challenger_metrics.json",dict(arms=res,per_query=sha(dest),model=sha(RESULTS/"challenger_model.json"),
         post_spectral_exploratory=True,fresh_confirmation_required=True))
    print("Modelo frente al líder",res["independent"]["open"]["all"],res["dual"]["open"]["all"],flush=True)


def finish():
    while not (RESULTS/"verified.json").is_file():
        state=read(RESULTS/"core_state.json")
        if state["phase"] in {"ERROR","CANCELED","CANCELLED"} and not (RESULTS/"core_receipt.json").is_file() and (WORK/f"remote_v{state['version']}/output_names.json").exists():
            raise RuntimeError("Recuperar primero el núcleo registrado en core_state.json.")
        time.sleep(50)
    fetch_inputs()
    predict()
    score()
    from close import report
    report()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["history_independent","history_dual","fit","inputs","predict","score","finish"])
    phase=p.parse_args().stage
    if phase.startswith("history_"):
        history_search(phase.removeprefix("history_"))
    else:
        {"fit":fit,"inputs":fetch_inputs,"predict":predict,"score":score,"finish":finish}[phase]()

"""Score fixed actions. Preserve V589's SMILES-based candidate movement and first metric-key occurrence."""
import argparse

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from common import HERE,RESULTS,WORK,read,save,sha
from search import key_reader

STAGES=("independent","dual")
MODES=("open","withdrawn")
ARMS=("base","native","strict","model")


def policies():
    model=sha(RESULTS/"model.json")
    panel=read(RESULTS/"panel.json")
    assert panel["truth"]==sha(WORK/"truth.csv")
    reserve=set(read(WORK/"reserve_indices.json"))
    actions={}
    for stage in STAGES:
        proof=read(RESULTS/f"{stage}_policy_lock.json")
        dest=WORK/f"{stage}_policy.json"
        assert proof["model"]==model and proof["predictions"]==sha(dest)
        actions[stage]=read(dest)
        assert set(actions[stage])==reserve
    truth=pd.read_csv(WORK/"truth.csv").set_index("query").loc[sorted(reserve)]
    assert truth.split.eq("reserve").all() and truth.scaffold.is_unique
    return actions,truth


def signals():
    actions,truth=policies()
    rows=[]
    for stage in STAGES:
        available=read(WORK/f"{stage}_exact_presence.json")
        for q,t in truth.iterrows():
            for mode,act in actions[stage][q].items():
                hit=act["native"]
                correct=bool(hit and act["key"]==t.key)
                same_formula=False
                if hit:
                    mol=Chem.MolFromSmiles(act["smiles"])
                    same_formula=mol is not None and rdMolDescriptors.CalcMolFormula(mol)==t.formula
                assert not(mode=="withdrawn" and correct)
                rows.append(dict(stage=stage,mode=mode,query=q,key=t.key,source=t.source,scaffold=int(t.scaffold),
                    design=t.design,exact=bool(available[q] and mode=="open"),native=hit,strict=act["strict"],
                    model=act["model"],correct=correct,same_formula=same_formula,candidate=act.get("key"),
                    reference=act.get("reference"),probability=act.get("prob"),cosine=act.get("cosine"),copy=act.get("copy",False)))
    data=pd.DataFrame(rows)
    dest=RESULTS/"coincidencias_por_consulta.csv"
    data.to_csv(dest,index=False,lineterminator="\n")
    def summary(g):
        v=g.native
        return dict(n=len(g),has_exact_reference=int(g.exact.sum()),native_hits=int(v.sum()),correct=int(g.correct.sum()),
            false_isomers=int((v&~g.correct&g.same_formula).sum()),false_other=int((v&~g.correct&~g.same_formula).sum()),
            model_kept_true=int((g.model&g.correct).sum()),model_kept_false=int((g.model&~g.correct).sum()),
            blocked_true=int((g.correct&~g.model).sum()),blocked_false=int((v&~g.correct&~g.model).sum()),
            strict_kept_true=int((g.strict&g.correct).sum()),strict_kept_false=int((g.strict&~g.correct).sum()),
            duplicate_winners=int(g["copy"].sum()))
    res={}
    for (stage,mode),g in data.groupby(["stage","mode"]):
        res.setdefault(stage,{})[mode]=dict(all=summary(g),sources={k:summary(s) for k,s in g.groupby("source")})
    save(RESULTS/"signals.json",dict(arms=res,rows=sha(dest),model=sha(RESULTS/"model.json")))
    print("Aciertos de biblioteca en la reserva",res["independent"]["open"]["all"],flush=True)


def changed(sequence,event,arm,confidence):
    if arm=="base" or not event[arm] or confidence>=.90:
        return list(sequence)
    item=event["smiles"]
    return ([item]+[s for s in sequence if s!=item])[:25]


def reciprocal_ranks(v):
    return np.divide(1.,v,out=np.zeros(len(v)),where=v>0)


def ranksum(g):
    native=g.native.to_numpy(int)
    # Exactly one molecule per scaffold in every panel or stratum.
    assert g.scaffold.is_unique
    samples=np.random.default_rng(94031).integers(len(g),size=(5000,len(g)))
    out={}
    for arm in ARMS:
        a=g[arm].to_numpy(int)
        d=reciprocal_ranks(a)-reciprocal_ranks(native)
        lo,hi=np.quantile(d[samples].mean(axis=1),[.025,.975])
        out[arm]=dict(n=len(g),top1=int((a==1).sum()),top25=int((a>0).sum()),mrr=float(reciprocal_ranks(a).mean()),
                delta=float(d.mean()),ci95=[float(lo),float(hi)],gained_top1=int(((native!=1)&(a==1)).sum()),
                lost_top1=int(((native==1)&(a!=1)).sum()),gained_top25=int(((native==0)&(a>0)).sum()),
                lost_top25=int(((native>0)&(a==0)).sum()),improved=int((d>0).sum()),worsened=int((d<0).sum()))
    return out


def rankings():
    actions,truth=policies()
    core=read(RESULTS/"core_receipt.json")
    folder=WORK/f"remote_v{core['version']}"
    assert sha(folder/"r94_base.csv")==core["base"] and sha(folder/"r94_confidence.csv")==core["confidence"]
    baseline=pd.read_csv(folder/"r94_base.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
    published=pd.read_csv(folder/"r94_confidence.csv").set_index("molecule_id").library_max
    evidence=pd.read_parquet(folder/"frozen_candidate_evidence.parquet",columns=["molecule_id","library_max"])
    conf=evidence.groupby("molecule_id",sort=False).library_max.first().astype(float)
    np.testing.assert_allclose(published.loc[conf.index],conf,rtol=1e-7)
    assert set(baseline.index)==set(conf.index)==set(truth.index)
    key=key_reader()
    rows=[]
    for stage in STAGES:
        exact=read(WORK/f"{stage}_exact_presence.json")
        for q,t in truth.iterrows():
            start=[s for s in baseline[q].split(";") if s]
            before=[key(s) for s in start]
            assert 1<=len(start)<=25 and all(before)
            for mode,act in actions[stage][q].items():
                record=dict(query=q,key=t.key,source=t.source,scaffold=int(t.scaffold),design=t.design,stage=stage,mode=mode,
                            has_exact=bool(exact[q] and mode=="open"),library_max=float(conf[q]),native_spectral_hit=act["native"],
                            candidate=act.get("key"),candidate_correct=bool(act.get("key")==t.key))
                for arm in ARMS:
                    seq=changed(start,act,arm,conf[q])
                    keys=[key(s) for s in seq]
                    record[arm]=next((i for i,k in enumerate(keys,1) if k==t.key),0)
                    record[arm+"_changed"]=keys!=before
                rows.append(record)
    frame=pd.DataFrame(rows)
    f=RESULTS/"puestos_por_consulta.csv"
    frame.to_csv(f,index=False,lineterminator="\n")
    result={}
    for (stage,mode),g in frame.groupby(["stage","mode"]):
        active=g.native_changed
        ceiling=np.maximum(0.,reciprocal_ranks(g.base.to_numpy())-reciprocal_ranks(g.native.to_numpy()))
        result.setdefault(stage,{})[mode]=dict(all=ranksum(g),sources={s:ranksum(group) for s,group in g.groupby("source")},
            presence={str(k):ranksum(t) for k,t in g.groupby("has_exact")},
            promotions=int(active.sum()),native_correct_promotions=int((active&g.candidate_correct).sum()),
            blocked_genuine_promotions=int((active&g.candidate_correct&~g.model_changed).sum()),
            blocked_false_promotions=int((active&~g.candidate_correct&~g.model_changed).sum()),
            protected_by_native=int((g.native_spectral_hit&g.library_max.ge(.90)).sum()),
            harmful_native_promotions=int((ceiling>0).sum()),oracle_veto_gain=float(ceiling.mean()))
    m=result["independent"]["open"]["all"]["model"]
    save(RESULTS/"metrics.json",dict(arms=result,paired_reserve=core["n"],core=sha(RESULTS/"core_receipt.json"),
           per_query=sha(f),model=sha(RESULTS/"model.json"),primary_positive=bool(m["delta"]>0 and m["ci95"][0]>0),
           public_score_measured=False))
    print("Resultado primario",m,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["signals","rankings"])
    args=p.parse_args()
    signals() if args.stage=="signals" else rankings()

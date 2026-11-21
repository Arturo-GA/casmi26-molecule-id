"""Held-out feature-group perturbations and case-by-case accounting for the original experiment."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,OLD_CACHE,PREV,R80_CACHE,ROOT,read,save,sha
from experiment import development_truth
from measurements import SIMPLE
from stress_eval import fixed_evaluation


def diagnostic():
    locked=read(HERE/"model_lock.json")
    assert sha(CACHE/"confidence.joblib")==locked["model"]
    learners=joblib.load(CACHE/"confidence.joblib")
    f=pd.read_parquet(CACHE/"reference_features.parquet")
    truth=pd.read_csv(CACHE/"reference_truth.csv")
    truth=truth[truth.split.eq("test")].set_index("query").key
    lists=read(CACHE/"reference_lists.json")
    f=f[f["query"].isin(truth.index)].reset_index(drop=True)
    y=np.array([lists[q]["keys"][i]==truth[q] for q,i in f[["query","slot"]].itertuples(index=False,name=None)])
    indices=list(f.groupby("query",sort=False).indices.values())
    base={}
    for n,m in learners.items():
        p=m["model"].predict_proba(f[m["columns"]].astype(float))[:,1]
        base[n]=float(average_precision_score(y,p))
    model=learners["full"];columns=model["columns"];x=f[columns].astype(float)
    groups=dict(espectros_condicionados=[c for c in columns if c.startswith("conditional_")],
                masa_y_aducto=[c for c in columns if "mass_error" in c or c.startswith("adduct_logp")],
                puntuaciones_40_60=SIMPLE,
                calidad_y_adquisicion=[c for c in columns if c in ("scans","unique_adducts","has_negative","mass","spread_ppm",
                    "peak_support","min_peak_support","spectral_entropy","dominant_fraction","log_base_peak","base_peak_range",
                    "max_ev","energy_span","paired_shape","supported_conditions","extra_conditions")])
    result={}
    for name,cols in groups.items():
        losses=[]
        for seed in range(4):
            rng=np.random.default_rng(8530+seed)
            shuffled=x.copy()
            if name=="calidad_y_adquisicion":
                donor=rng.permutation(len(indices));values=x[cols].to_numpy()
                swapped=np.empty_like(values)
                for i,ix in enumerate(indices):swapped[ix]=values[indices[donor[i]][0]]
                shuffled[cols]=swapped
            else:
                order=np.arange(len(f))
                for ix in indices:
                    if len(ix)>1:order[ix]=np.roll(ix,int(rng.integers(1,len(ix))))
                shuffled[cols]=x[cols].to_numpy()[order]
            scores=model["model"].predict_proba(shuffled)[:,1]
            losses.append(base["full"]-float(average_precision_score(y,scores)))
        result[name]=dict(mean_ap_drop=float(np.mean(losses)),range=[min(losses),max(losses)])
    save(HERE/"column_evidence.json",dict(average_precision=base,perturbed=result,candidates=len(y),positives=int(y.sum()),
          test_queries=int(f["query"].nunique()),diagnostic_only=True))


def cases():
    truth=development_truth().set_index("query")
    original=pd.read_csv(PREV/"catalog_by_query.csv").set_index("query")
    ranks=pd.read_csv(HERE/"catalog_development_by_query.csv").set_index("query")
    lists=read(CACHE/"panel_lists.json")
    nominations=read(OLD_CACHE/"r84_catalog.json")["by_query"]
    actions=read(CACHE/"panel_actions.json")["by_query"]
    feat=pd.read_parquet(CACHE/"panel_features.parquet").set_index(["query","slot"])
    library=pd.read_csv(ROOT/".cache/r79_v589_core_v1/pool_popularity.csv",usecols=["smiles","compound_name"])
    names=library.drop_duplicates("smiles").set_index("smiles").compound_name.to_dict()
    rows=[]
    for q,r in ranks.iterrows():
        if not (original.at[q,"changed_two_energies"] or r.act_r84):continue
        t=truth.at[q,"key"];lst=lists[q];default=lst["keys"][:lst["n"]]
        entry=nominations.get(q);a=actions[q]
        changed=r.act_r84;new=lst["keys"][-1] if changed else None
        old_slot=lst["n"]-1 if changed and lst["n"]==25 else None
        evicted=default[old_slot] if old_slot is not None else None
        pos=lst["keys"].index(t) if t in lst["keys"] else None
        label=("rescatada" if not r.baseline and r.r84 else "expulsada" if r.baseline and not r.r84 else
               "descendió dentro del top 25" if r.r84>r.baseline>0 else "puesto conservado")
        newaction=a.get("full")
        truth_smi=entry["structures"][entry["keys"].index(t)] if entry and t in entry["keys"] else None
        record=dict(consulta=q,biblioteca=r.source,clave_correcta=t,nombre_correcto=names.get(truth_smi),
            puesto_base=int(r.baseline),puesto_r83=int(original.at[q,"two_energies"]),puesto_r84=int(r.r84),
            puesto_r85=int(r.full),evento_r84=label,puesto_cero="ausente",
            candidata_r84=new,nombre_candidata_r84=names.get(lst["smiles"][-1]) if changed else None,
            expulsada_por_r84=evicted,puesto_insercion_r85=(newaction[0]+1) if newaction else None,
            puesto_retirado_r85=(newaction[1]+1) if newaction and newaction[1]<lst["n"] else None,
            clave_retirada_r85=default[newaction[1]] if newaction and newaction[1]<lst["n"] else None)
        if entry and t in entry["keys"]:
            i=entry["keys"].index(t);s=np.asarray(entry["genuine"])
            record["puesto_espectral_correcta_catalogo"]=1+int((s.mean(1)>s[i].mean()).sum())
            record["tamano_catalogo"]=len(s)
        for name,i in [("correcta",pos),("nueva",lst["n"] if changed else None)]:
            if i is not None and (q,i) in feat.index:
                for col in ["score40","score60","conditional_extra","conditional_stepped","conditional_low","conditional_negative",
                            "mass_error_ppm","peak_support","log_base_peak"]:
                    record[name+"_"+col]=feat.at[(q,i),col]
        rows.append(record)
    df=pd.DataFrame(rows).sort_values(["evento_r84","consulta"])
    assert sum(df.evento_r84.eq("rescatada"))==22 and sum(df.evento_r84.eq("expulsada"))==2
    df.to_csv(HERE/"auditoria_por_molecula.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    extra={}
    for n,tag,answers in [("panel","catalog_development",truth.reset_index()),
                           ("reference","external_test",pd.read_csv(CACHE/"reference_truth.csv").query("split=='test'"))]:
        f=pd.read_csv(HERE/(tag+"_by_query.csv"))
        ls=lists if n=="panel" else read(CACHE/"reference_lists.json")
        acts=actions if n=="panel" else read(CACHE/"reference_actions.json")["by_query"]
        extra[tag]=fixed_evaluation(ls,acts,answers,f)
    save(HERE/"fixed_slot_diagnostic.json",extra)
    print("Auditoría por consulta",len(df),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        cases();diagnostic()

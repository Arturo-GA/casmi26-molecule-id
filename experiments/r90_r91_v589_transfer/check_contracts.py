"""Independent checks of identities, first ranks, catalogue exclusions and checkpoint rankings."""
from datetime import datetime

import numpy as np
import pandas as pd

from public_scorer import EXP,HERE,RESULTS,WORK,development,read,save,sha


def first(keys, target):
    return next((i for i,k in enumerate(keys,1) if k==target),0)


def summary(ranks):
    values = np.asarray(ranks)
    return dict(top25=int((values>0).sum()),top1=int((values==1).sum()),
                mrr=float(sum(1/r for r in values if r)/len(values)))


def validate_panel(panel):
    regular = read(WORK/f"{panel}_blind.json")
    same = read(WORK/f"{panel}_same_blind.json")
    labels = pd.read_csv(RESULTS/f"{panel}_por_consulta.csv").set_index("query")
    strict = pd.read_csv(RESULTS/f"{panel}_same_por_consulta.csv").set_index("query")
    metrics = read(RESULTS/f"{panel}_metrics.json")
    treatment = read(RESULTS/f"{panel}_same_metrics.json")
    assert set(labels.index)==set(regular)==set(same)==set(strict.index)
    assert metrics["per_query"]==sha(RESULTS/f"{panel}_por_consulta.csv")
    assert treatment["per_query"]==sha(RESULTS/f"{panel}_same_por_consulta.csv")
    assert labels.key.equals(strict.key)
    for q,target in labels.key.items():
        for row in (regular[q],same[q]):
            pool = set(row["pool"])
            assert len(pool)==len(row["pool"])<=256
            for arm in ("r85","r86","two_next","contrast","guard"):
                assert len(row[arm])<=25 and set(row[arm])-set(row["original"])<=pool
            for base,new in (("r85","r86"),("r86","guard")):
                n = min(10,len(row[base]))
                assert row[base][:n]==row[new][:n]
                assert sum(a!=b for a,b in zip(row[base],row[new]))+abs(len(row[base])-len(row[new]))<=1
        assert regular[q]["pool"]==same[q]["pool"] and regular[q]["original"]==same[q]["original"]
        for name in ("original","r85","r86","two_next","contrast","guard"):
            assert first(regular[q][name],target)==labels.at[q,name]
        assert first(same[q]["guard"],target)==strict.at[q,"same"]
        assert labels.at[q,"guard"]==strict.at[q,"adaptive"]
        if panel!="dev" and labels.at[q,"withdrawn"]:
            assert target not in regular[q]["pool"]
    for arm in ("original","r85","r86","two_next","contrast","guard"):
        actual = summary(labels[arm])
        expected = metrics["overall"]["ranks"][arm]
        assert all(np.isclose(expected[key],v) for key,v in actual.items())
    expected = treatment["overall"]["original_vs_same"]
    a,b = strict.original.to_numpy(),strict.same.to_numpy()
    assert int(((a==0)&(b>0)).sum())==expected["added"]
    assert int(((a>0)&(b==0)).sum())==expected["lost"]
    assert np.array_equal(a[(a>0)&(b>0)],b[(a>0)&(b>0)])
    return labels


def check_networks(labels):
    ids = development()
    assert ids==set(labels.index)
    source = pd.read_parquet(WORK/"dev_pool.parquet")
    for arm in ("public","v80"):
        path = WORK/f"dev_{arm}.parquet"
        receipt = read(RESULTS/f"r91_{arm}.json")
        assert receipt["output"]==sha(path) and receipt["valid"]==len(ids)
        frame = pd.read_parquet(path)
        assert frame.neural_ok.all() and source[["molecule_id","baseline_rank","key"]].equals(frame[["molecule_id","baseline_rank","key"]])
        source[arm] = frame.neural_score
    score_columns = ["public","v80"]
    g = source.groupby("molecule_id")[score_columns]
    z = (source[score_columns]-g.transform("mean"))/g.transform("std",ddof=0).clip(lower=1e-6)
    source["blend"] = (z.public+z.v80)/2
    blind = read(WORK/"dev_blind.json")
    rankings = {n:[] for n in [*score_columns,"blend"]}
    for q, group in source.groupby("molecule_id"):
        for name in rankings:
            ordered = group.sort_values([name,"baseline_rank"],ascending=[False,True]).key.iloc[:25].tolist()
            rankings[name].append(first(ordered,labels.at[q,"key"]))
            if name=="blend":
                assert ordered==blind[q]["original"], q
    return {name:summary(ranks) for name,ranks in rankings.items()}


def simultaneous(tags):
    runs = [read(next((HERE/"runs").glob(f"*_{tag}/run.json"))) for tag in tags]
    assert all(r["status"]=="COMPLETE" and r["gpu"] for r in runs)
    overlap = (min(datetime.fromisoformat(r["end_utc"]) for r in runs)-
               max(datetime.fromisoformat(r["start_utc"]) for r in runs)).total_seconds()
    assert overlap>0
    return overlap


def check_catalogue(panel, labels):
    parent=read(WORK/f"{panel}_blind.json")
    rows=read(WORK/f"{panel}_catalogue_blind.json")
    report=read(RESULTS/f"{panel}_catalogue_metrics.json")
    assert report["by_query"]==sha(RESULTS/f"{panel}_catalogue_por_consulta.csv")
    assert set(rows)==set(labels.index)
    changes=gains=losses=0
    for q,r in rows.items():
        old,new,action=r["original"],r["outcome"],r["action"]
        ref=parent[q]["pool"][:25]
        assert old==parent[q]["original"] and len(new)<=25
        if action:
            slot,added=action
            assert added in ref and added not in old
            assert slot==len(old) or (slot>=10 and old[slot] not in ref)
            assert new==old[:slot]+[added]+old[slot+1:]
            changes+=1
        else:
            assert old==new
        a,b=first(old,labels.at[q,"key"]),first(new,labels.at[q,"key"])
        assert not (a and b and a!=b)
        gains+=int(a==0 and b>0)
        losses+=int(a>0 and b==0)
    result=report["overall"]["delta"]
    assert (changes,gains,losses)==(result["changed"],result["added"],result["lost"])
    missed=labels.loc[labels.original.eq(0)]
    return dict(changed=changes,gains=gains,losses=losses,
                original_misses=len(missed),misses_in_top25_catalogue=int(missed.pool_rank.between(1,25).sum()),
                misses_deeper_in_catalogue=int(missed.pool_rank.gt(25).sum()),misses_outside_catalogue=int(missed.pool_rank.eq(0).sum()))


def verify_control(panel, labels):
    source = read(WORK/f"{panel}_blind.json")
    spectral = read(WORK/f"{panel}_catalogue_blind.json")
    variant = read(WORK/f"{panel}_prior_blind.json")
    report=read(RESULTS/f"{panel}_prior_metrics.json")
    assert report["by_query"]==sha(RESULTS/f"{panel}_prior_por_consulta.csv")
    final, rescues, expelled = [], [], []
    for q,target in labels.key.items():
        r=spectral[q]
        out=list(r["original"])
        if r["action"]:
            slot=r["action"][0]
            eligible=[k for k in source[q]["pool"][:25] if k not in out]
            assert eligible
            out[slot:slot+1]=eligible[:1]
        assert out==variant[q]
        a,b=first(r["original"],target),first(out,target)
        assert not (a and b and a!=b)
        if not a and b:
            rescues.append(q)
        if a and not b:
            expelled.append(q)
        final.append(b)
    expected=report["overall"]
    assert len(rescues)==expected["versus_original"]["added"] and len(expelled)==expected["versus_original"]["lost"]
    assert all(np.isclose(expected[k],v) for k,v in summary(final).items())
    changed=labels.loc[rescues]
    return dict(confirmed_gains=len(rescues),confirmed_losses=len(expelled),
                gain_scaffolds=int(changed.scaffold.nunique()),gain_catalogue_ranks=changed.pool_rank.tolist(),
                gains_by_source=changed.source.value_counts().to_dict())


def decisive_cases():
    base=pd.read_csv(RESULTS/"dev_por_consulta.csv").set_index("query")
    control=pd.read_csv(RESULTS/"dev_prior_por_consulta.csv").set_index("query")
    decisions=read(WORK/"dev_blind.json")
    relevant=base[(base.original.eq(0)&control.prior.gt(0)) | (base.original.gt(0)&base.guard.eq(0))]
    public_ranks={}
    for arm in ("public","v80"):
        frame=pd.read_parquet(WORK/f"dev_{arm}.parquet",columns=["molecule_id","baseline_rank","key","neural_score"])
        subset=frame[frame.molecule_id.isin(relevant.index)].sort_values(
            ["molecule_id","neural_score","baseline_rank"],ascending=[True,False,True])
        subset["position"]=subset.groupby("molecule_id").cumcount()+1
        public_ranks[arm]=subset.set_index(["molecule_id","key"]).position.to_dict()
    rows=[]
    for q,r in relevant.iterrows():
        c=control.loc[q]
        if c.prior and not r.original:
            case,admitted,removed="recuperada_por_catalogo",c.admitted,c.removed
        else:
            before,after=("r85","r86") if r.r86==0 else ("r86","guard")
            pos=decisions[q][before].index(r.key)
            case="expulsada_por_"+("R86" if after=="r86" else "R89")
            admitted,removed=decisions[q][after][pos],r.key
        rows.append(dict(caso=case,consulta=q,identidad_correcta=r.key,esqueleto=int(r.scaffold),
                         puesto_catalogo=int(r.pool_rank),puesto_sanpier=public_ranks["public"][q,r.key],
                         puesto_v80=public_ranks["v80"][q,r.key],puesto_base=int(r.original),
                         puesto_variante_adaptativa=int(r.guard),puesto_control_catalogo=int(c.prior),
                         entrada_en_el_cambio=admitted,salida_en_el_cambio=removed))
    frame=pd.DataFrame(rows).sort_values(["caso","consulta"])
    frame.to_csv(RESULTS/"casos_decisivos.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    frames = {p:validate_panel(p) for p in ("r74","r78","dev")}
    archive = pd.concat([frames["r74"],frames["r78"]])
    assert len(archive)==archive.key.nunique()==archive.scaffold.nunique()==80
    info = dict(queries_checked=sum(len(x) for x in frames.values()),historical_distinct=archive.key.nunique(),
                expected_historical_ranks=sum(read(RESULTS/f"{p}_metrics.json")["historical_ranks_reproduced"] for p in ("r74","r78")),
                overlaps_archive_development=dict(identities=len(set(archive.key)&set(frames["dev"].key)),
                                                  scaffolds=len(set(archive.scaffold)&set(frames["dev"].scaffold))),
                simultaneous_seconds=dict(public_scorers=simultaneous(("public","v80"))),
                public_networks=check_networks(frames["dev"]))
    save(RESULTS/"verification.json",info)
    print(info)
    if all((RESULTS/f"{p}_catalogue_metrics.json").exists() for p in frames):
        audited={p:check_catalogue(p,f) for p,f in frames.items()}
        save(RESULTS/"verification_catalogue.json",audited)
        print(audited)
    if all((RESULTS/f"{p}_prior_metrics.json").exists() for p in frames):
        controlled={p:verify_control(p,f) for p,f in frames.items()}
        save(RESULTS/"verification_prior.json",controlled)
        decisive_cases()
        print(controlled)

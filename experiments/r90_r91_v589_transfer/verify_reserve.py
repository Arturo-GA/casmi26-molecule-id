"""Reconstruct first ranks and every final catalogue substitution from the sealed listings."""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from public_scorer import BANK, EXP, RESULTS, ROOT, R80, WORK, development, read, save, sha

sys.path.insert(0,str(ROOT/"tools"))
from metric_key import metric_key


def first(seq,target):
    return next((i for i,key in enumerate(seq,1) if key==target),0)


def original_lists(before_external=False):
    remote=R80/"remote_v1"
    lock=read(remote/"r80_lock.json")
    recovery=EXP/"r80_v589_polarity/recovery_v1.json"
    assert lock["recovery"]==sha(recovery)
    if before_external:
        source=R80/"recovery_v1/original/submission.csv"
        assert sha(source)==read(recovery)["baseline_before_external"]
    else:
        source=remote/"r80_blind_rankings.csv"
        assert sha(source)==lock["prediction_sha"]
    by_smiles=pd.read_parquet(R80/"recovery_v1/original/frozen_candidate_evidence.parquet",columns=["smiles","metric_key"]).drop_duplicates()
    assert by_smiles.smiles.is_unique and by_smiles.metric_key.notna().all()
    known=by_smiles.set_index("smiles").metric_key.to_dict()
    listings=pd.read_csv(source,keep_default_na=False).set_index("molecule_id").smiles
    def identify(s):
        if s not in known:
            known[s]=metric_key(s)
        return known[s]
    base={q:[identify(s.strip()) for s in seq.split(";") if s.strip()] for q,seq in listings.items()}
    assert len(base)==500 and all(1<=len(r)<=25 and all(r) for r in base.values())
    return base, listings, lock


def baseline():
    base,smiles,lock=original_lists()
    truth_file=R80/"evaluation_only.csv"
    assert sha(truth_file)==read(EXP/"r80_v589_polarity/panel.json")["truth"]
    labels=pd.read_csv(truth_file).set_index("query")
    reserve=set(base)-development()
    expected={q for q,t in labels.iterrows() if not t.known_prior_scaffold and
              hashlib.sha256(f"R80|reserve|{int(t.scaffold)}".encode()).digest()[0]<128}
    assert reserve==expected and len(reserve)==199
    labels["original"]=[first(base[q],k) for q,k in labels.key.items()]
    early=pd.read_csv(RESULTS/"dev_prior_por_consulta.csv").set_index("query")
    old_wins=early[early.original.eq(0)&early.prior.gt(0)]
    old=old_wins[["key","source","prior"]].join(labels[["original"]])
    assert len(old)==7
    old.rename(columns={"prior":"puesto_ensayo_desarrollo","original":"puesto_v589_real"}).to_csv(
        RESULTS/"siete_rescates_en_v589.csv",index=True,lineterminator="\n")
    hold=labels.loc[sorted(reserve)]
    ranks=hold.original.to_numpy()
    audit=dict(queries=len(hold),scaffolds=int(hold.scaffold.nunique()),top1=int((ranks==1).sum()),
               top25=int((ranks>0).sum()),mrr=float(np.divide(1.,ranks,out=np.zeros(len(ranks)),where=ranks>0).mean()),
               seven_development_positions=old.original.tolist(),baseline_sha=lock["prediction_sha"])
    save(RESULTS/"v589_reserve_baseline.json",audit)
    return base,hold,smiles


def check():
    original,hold,smiles=baseline()
    previous,previous_smiles,_=original_lists(before_external=True)
    promotions={q for q in original if original[q][0]!=previous[q][0]}
    assert promotions==set(read(EXP/"r80_v589_polarity/recovery_v1.json")["changed_queries"])
    assert sha(BANK)==read(EXP/"r86_inverse_fingerprint/results/confirmation_lock.json")["bank"]
    bank={q:p["pool"] for q,p in read(BANK).items() if q in hold.index}
    same=read(WORK/"reserve_same_blind.json")
    adaptive=read(WORK/"reserve_adaptive.json")
    nominate=read(WORK/"reserve_catalogue_blind.json")
    priority=read(WORK/"reserve_prior_blind.json")
    for file,lock,field in [("reserve_same_blind.json","reserve_same_lock.json","decisions"),
                            ("reserve_adaptive.json","reserve_same_lock.json","parent"),
                            ("reserve_catalogue_blind.json","reserve_catalogue_lock.json","decisions"),
                            ("reserve_prior_blind.json","reserve_prior_lock.json","actions")]:
        assert sha(WORK/file)==read(RESULTS/lock)[field]
    assert all(set(d)==set(hold.index) for d in (bank,same,adaptive,nominate,priority))
    independent=read(WORK/"reserve_direct_blind.json")
    receipt=read(RESULTS/"reserve_direct_lock.json")
    assert receipt["predictions"]==sha(WORK/"reserve_direct_blind.json") and set(independent)==set(hold.index)
    rows=[]
    for q,t in hold.iterrows():
        base=original[q]
        n=nominate[q]
        assert adaptive[q]["original"]==same[q]["original"]==n["original"]==base
        expected=list(base)
        candidates=[v[1] for v in bank[q][:25]]
        entry=evicted=None
        slot=None
        if n["action"]:
            j,spectral=n["action"]
            assert spectral in candidates and spectral not in base
            assert (j==len(base) and j<25) or (j>=10 and base[j] not in candidates)
            eligible=[k for k in candidates if k not in base]
            entry,evicted,slot=eligible[0],base[j] if j<len(base) else None,j+1
            expected[j:j+1]=[entry]
            assert n["outcome"]==base[:j]+[spectral]+base[j+1:]
        else:
            assert base==n["outcome"]
        assert expected==priority[q]
        assert independent[q]["prior"]==expected and independent[q]["action"]==n["action"]
        listings=dict(v589=base,r85=adaptive[q]["r85"],r86=adaptive[q]["r86"],adaptive=adaptive[q]["guard"],
                      same=same[q]["guard"],spectral=n["outcome"],prior=expected)
        row=dict(query=q,key=t.key,source=t.source,scaffold=int(t.scaffold),slot=slot,entrada=entry,salida=evicted)
        for arm,seq in listings.items():
            assert len(seq)<=25
            row[arm]=first(seq,t.key)
        row["antes_biblioteca_externa"]=first(previous[q],t.key)
        row["lider_cambiado_por_biblioteca"]=q in promotions
        if q in promotions:
            row["puesto_previo_del_nuevo_lider"]=first(previous[q],original[q][0])
            for field,lines in (("formula_lider_anterior",previous_smiles),("formula_nuevo_lider",smiles)):
                leader=Chem.MolFromSmiles(lines[q].split(";")[0].strip())
                row[field]=rdMolDescriptors.CalcMolFormula(leader)
        row["catalogue_rank"]=first([v[1] for v in bank[q]],t.key)
        rows.append(row)
    frame=pd.DataFrame(rows).set_index("query")
    for filename,columns in [("reserve_same_por_consulta.csv",dict(original="v589",adaptive="adaptive",same="same")),
                             ("reserve_catalogue_por_consulta.csv",dict(original="v589",catalogue="spectral")),
                             ("reserve_prior_por_consulta.csv",dict(original="v589",catalogue="spectral",prior="prior"))]:
        actual=pd.read_csv(RESULTS/filename).set_index("query").loc[frame.index]
        assert actual.key.equals(frame.key)
        for field,own in columns.items():
            assert np.array_equal(actual[field],frame[own])
    def measures(group):
        base=group.v589.to_numpy()
        result={}
        for arm in ("v589","r85","r86","adaptive","same","spectral","prior"):
            v=group[arm].to_numpy()
            result[arm]=dict(n=len(v),top1=int((v==1).sum()),top25=int((v>0).sum()),
                             mrr=float(np.divide(1.,v,out=np.zeros(len(v)),where=v>0).mean()),
                             gained=int(((base==0)&(v>0)).sum()),lost=int(((base>0)&(v==0)).sum()),
                             demoted=int(((base>0)&(v>base)).sum()))
        return result
    per=RESULTS/"reserva_verificada_por_consulta.csv"
    frame.to_csv(per,lineterminator="\n")
    missing=frame.loc[frame.v589.eq(0),["key","source","scaffold","catalogue_rank","slot"]].copy()
    missing["catalogue_size"]=[len(bank[q]) for q in missing.index]
    missing["coconut"]=hold.loc[missing.index,"coconut"]
    missing["pubchem_confirmado"]=hold.loc[missing.index,"annotated_cid"]
    missing.to_csv(RESULTS/"fallos_v589_reserva.csv",lineterminator="\n")
    previous_ranks=frame.antes_biblioteca_externa.to_numpy()
    lost_leads=(frame.antes_biblioteca_externa==1)&(frame.v589!=1)
    promoted=frame.loc[frame.lider_cambiado_por_biblioteca]
    external=dict(changed_leaders=int(frame.lider_cambiado_por_biblioteca.sum()),
                  previous_top1=int((previous_ranks==1).sum()),
                  previous_mrr=float(np.divide(1.,previous_ranks,out=np.zeros(len(frame)),where=previous_ranks>0).mean()),
                  gained_top1=int(((frame.antes_biblioteca_externa!=1)&(frame.v589==1)).sum()),
                  lost_top1=int(lost_leads.sum()),lost_leads_by_source=frame.loc[lost_leads,"source"].value_counts().to_dict(),
                  incoming_previous_position=promoted.puesto_previo_del_nuevo_lider.astype(int).value_counts().to_dict(),
                  same_formula=int((promoted.formula_lider_anterior==promoted.formula_nuevo_lider).sum()))
    result=dict(overall=measures(frame),by_source={s:measures(g) for s,g in frame.groupby("source")},
                missed=len(missing),missed_in_catalogue=int(missing.catalogue_rank.gt(0).sum()),
                ranks_2_to_5=int(frame.v589.between(2,5).sum()),ranks_6_to_25=int(frame.v589.between(6,25).sum()),
                checked=len(frame),scaffolds=frame.scaffold.nunique(),per_query=sha(per),last_external_layer=external)
    save(RESULTS/"reserva_verificada.json",result)
    print(result["overall"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["baseline","all"])
    if p.parse_args().stage=="baseline":
        baseline()
        print(read(RESULTS/"v589_reserve_baseline.json"),flush=True)
    else:
        check()

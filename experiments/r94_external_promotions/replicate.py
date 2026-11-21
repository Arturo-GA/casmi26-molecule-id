"""Evaluate the frozen library decision on disjoint MassBank TOF acquisitions."""
import argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import sys

from common import EXP,HERE,LOOKUP,MB,RESULTS,STRUCT,WORK,encode,massbank_rows,read,save,sha
from fit import probabilities,vector
from panel import history
from search import fingerprint,key_reader,peaks,reference_bank,search_one,summarize

sys.path.insert(0,str(EXP/"r80_v589_polarity"))
from prepare import closure


def prepare():
    frozen=sha(RESULTS/"model.json")
    old_keys,old_scaffolds,_=history()
    primary=pd.read_csv(WORK/"truth.csv")
    old_keys.update(primary.key)
    old_scaffolds.update(primary.scaffold)
    all_refs=pd.read_parquet(STRUCT,columns=["smiles","scaffold_group","inchikey14"]).merge(pd.read_parquet(LOOKUP),
                        left_on="smiles",right_on="normalized_smiles",validate="one_to_one")
    blocked=closure(all_refs,old_keys|set(all_refs.loc[all_refs.scaffold_group.isin(old_scaffolds),"metric_key"].dropna()))
    rows=all_refs[all_refs.scaffold_group.ge(0)&all_refs.metric_key.notna()&~all_refs.metric_key.isin(blocked.metric_key)&
                  ~all_refs.inchikey14.isin(blocked.inchikey14)&~all_refs.group_token.isin(blocked.group_token)].copy()
    raw=rows.groupby("inchikey14").agg({"scaffold_group":"nunique","metric_key":"nunique"})
    rows=rows[rows.inchikey14.isin(raw[(raw.metric_key==1)&(raw.scaffold_group==1)].index)].drop_duplicates("inchikey14").set_index("inchikey14")
    refs=massbank_rows()
    labs=set(refs.source_institution.str.strip().str.casefold())
    m=pd.read_parquet(MB,columns=["spectrum_id","smiles","inchikey","source_institution","instrument_type","adduct","ms_type",
        "num_peaks","formula","source","precursor_mz","ion_mode","mzs","intensities","collision_energy"])
    qlab=m.source_institution.fillna("").str.strip()
    use=m.source.eq("MassBank")&m.ms_type.eq("MS2")&m.instrument_type.str.fullmatch("LC-ESI-QTOF",case=False,na=False)
    use&=qlab.ne("")&~qlab.str.casefold().isin(labs)&~qlab.str.contains("RIKEN|NIST|Enveda",case=False,regex=True)
    use&=m.smiles.notna()&m.precursor_mz.gt(0)&m.num_peaks.ge(4)&(
         (m.adduct.eq("[M+H]+")&m.ion_mode.str.upper().eq("POSITIVE"))|(m.adduct.eq("[M-H]-")&m.ion_mode.str.upper().eq("NEGATIVE")))
    m=m[use].copy()
    m["raw"]=m.inchikey.str[:14]
    m=m.join(rows[["scaffold_group","metric_key"]],on="raw").dropna(subset=["metric_key"])
    # A raw key can span tautomers; resolve the stored source structure as well.
    key=key_reader()
    by_smiles={s:key(s) for s in m.smiles.unique()}
    m=m[m.smiles.map(by_smiles).eq(m.metric_key)]
    choices=m[["metric_key","scaffold_group","source_institution","formula"]].drop_duplicates(["metric_key","source_institution"]).copy()
    choices["order"]=[encode("replica",k+"|"+lab) for k,lab in zip(choices.metric_key,choices.source_institution)]
    chosen=choices.sort_values("order").drop_duplicates("scaffold_group").copy()
    chosen["query"]=["MB94_"+v[:16] for v in chosen.order]
    m=m.merge(chosen[["metric_key","source_institution","query"]],on=["metric_key","source_institution"])
    m["order"]=[encode("replica_acquisition",r) for r in m.spectrum_id]
    m=m.sort_values("order")
    m["repeat"]=m.groupby(["query","adduct","collision_energy"],dropna=False).cumcount()
    m=m.sort_values(["repeat","order"]).groupby("query",sort=False).head(6).sort_values(["query","spectrum_id"])
    answers=chosen.set_index("query")[["metric_key","scaffold_group","source_institution","formula"]]
    answers.columns=["key","scaffold","institution","formula"]
    answers.scaffold=answers.scaffold.astype(int)
    assert answers.scaffold.is_unique and answers.key.is_unique and not set(answers.key)&old_keys and not set(answers.scaffold)&old_scaffolds
    dest=WORK/"replica_queries.parquet"
    m[["query","spectrum_id","precursor_mz","adduct","mzs","intensities"]].to_parquet(dest,index=False)
    answers.to_csv(WORK/"replica_truth.csv",lineterminator="\n")
    represented=set(answers.key)
    subset=closure(all_refs,represented)
    # If two metric identities live in one alias group, withdraw both for that query.
    groups=subset.groupby("group_token").metric_key.agg(lambda series:set(series.dropna()))
    raw_group=subset.groupby("inchikey14").metric_key.agg(lambda series:set(series.dropna()))
    neighbors=defaultdict(set)
    for coll in list(groups)+list(raw_group):
        for k in coll:
            neighbors[k].update(coll)
    masks={}
    for q,k in answers.key.items():
        pending=[k]
        seen={k}
        while pending:
            new=neighbors[pending.pop()]-seen
            seen.update(new)
            pending.extend(new)
        masks[q]=sorted(seen)
    save(WORK/"replica_withdrawal.json",masks)
    save(RESULTS/"replica_panel.json",dict(protocol=sha(HERE/"REPLICA.txt"),model=frozen,queries=sha(dest),
         labels=sha(WORK/"replica_truth.csv"),mask=sha(WORK/"replica_withdrawal.json"),identities=len(answers),spectra=len(m),
         query_institutions=sorted(answers.institution.unique()),reference_institutions=sorted(labs)))
    print("Réplica sellada",len(answers),len(m),answers.institution.nunique(),flush=True)


def run():
    panel=read(RESULTS/"replica_panel.json")
    model=read(RESULTS/"model.json")
    assert sha(RESULTS/"model.json")==panel["model"] and sha(HERE/"REPLICA.txt")==panel["protocol"]
    assert sha(WORK/"replica_queries.parquet")==panel["queries"] and sha(WORK/"replica_withdrawal.json")==panel["mask"]
    data=pd.read_parquet(WORK/"replica_queries.parquet")
    curatemask=read(WORK/"replica_withdrawal.json")
    scans=defaultdict(list)
    fps=set()
    for r in data.itertuples():
        p=r.precursor_mz
        m,i=peaks(r.mzs,r.intensities,p)
        full_m,full_i=peaks(r.mzs,r.intensities)
        fps.update((fingerprint(m,i),fingerprint(full_m,full_i)))
        if len(i):
            i=i/i.max()
        sign=1 if r.adduct.endswith("+") else -1
        scans[r.query].append((p,sign,m,i,r.adduct))
    key=key_reader()
    bank,prec,dups=reference_bank("independent",np.sort(data.precursor_mz.unique()),fps,key)
    out={}
    for q,query in scans.items():
        options,have=search_one(query,bank,prec,key)
        arms={}
        for mode,mask in [("open",set()),("withdrawn",set(curatemask[q]))]:
            e=summarize(options,mask,len(query),dups)
            prob=float(probabilities(vector(e),model)) if e["hit"] else 0.
            arms[mode]=dict(native=e["hit"],model=e["hit"] and prob>=model["threshold"],
                strict=e["hit"] and e["features"]["cosine"]>=.90,candidate=e.get("key"),smiles=e.get("smiles"),probability=prob)
        out[q]=dict(arms=arms,available=sorted(have))
    dest=WORK/"replica_blind.json"
    save(dest,out)
    save(RESULTS/"replica_lock.json",dict(predictions=sha(dest),panel=sha(RESULTS/"replica_panel.json"),
         model=panel["model"],duplicates_removed=len(dups),program=sha(HERE/"replicate.py")))
    out=read(dest)
    assert sha(WORK/"replica_truth.csv")==panel["labels"]
    labels=pd.read_csv(WORK/"replica_truth.csv").set_index("query")
    rows=[]
    for q,t in labels.iterrows():
        for mode,e in out[q]["arms"].items():
            correct=t.key==e["candidate"]
            assert not (mode=="withdrawn" and correct)
            mol=Chem.MolFromSmiles(e["smiles"]) if e["native"] else None
            same_formula=(rdMolDescriptors.CalcMolFormula(mol)==t.formula) if mol is not None else False
            rows.append(dict(query=q,source=t.institution,scaffold=t.scaffold,key=t.key,mode=mode,
                    has_reference=mode=="open" and t.key in out[q]["available"],correct=correct,same_formula=same_formula,
                    **{k:v for k,v in e.items() if k!="smiles"}))
    frame=pd.DataFrame(rows)
    per=RESULTS/"replica_por_consulta.csv"
    frame.to_csv(per,index=False,lineterminator="\n")
    res={}
    for mode,g in frame.groupby("mode"):
        stats={}
        for arm in ("native","model","strict"):
            stats[arm]=dict(accepted_true=int((g[arm]&g.correct).sum()),accepted_false=int((g[arm]&~g.correct).sum()),
                     blocked_true=int((~g[arm]&g.correct).sum()),blocked_false=int((g.native&~g.correct&~g[arm]).sum()))
        res[mode]=dict(n=len(g),present=int(g.has_reference.sum()),hits=int(g.native.sum()),isomer_errors=int((g.native&~g.correct&g.same_formula).sum()),**stats)
    save(RESULTS/"replica.json",dict(conditions=res,rows=sha(per),lock=sha(RESULTS/"replica_lock.json"),mrr_measured=False))
    print("Réplica independiente",res,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["prepare","run"])
    step=p.parse_args().step
    prepare() if step=="prepare" else run()

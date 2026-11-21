"""Independent replay of the native V589 cell and identity-based verification of R94."""
import argparse
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import textwrap

import numpy as np
import pandas as pd

from common import EXP,HATA,HERE,MB,NOTEBOOK,RESULTS,WORK,massbank_rows,read,save,sha
from search import fingerprint,in_window,key_reader,match,observations,peaks,reference_bank


def verify_labels():
    from rdkit import rdBase
    from metric_key import metric_key
    from panel import history
    assert rdBase.rdkitVersion=="2026.03.3"
    primary=pd.read_csv(WORK/"truth.csv")
    replica=pd.read_csv(WORK/"replica_truth.csv")
    old_keys,old_scaffolds,_=history()
    assert not set(primary.key)&old_keys and not set(primary.scaffold)&old_scaffolds
    assert not set(replica.key)&(old_keys|set(primary.key)) and not set(replica.scaffold)&(old_scaffolds|set(primary.scaffold))
    assert primary.scaffold.is_unique and primary.key.is_unique and replica.scaffold.is_unique and replica.key.is_unique
    known={}
    for fname in ("independent_events.json","dual_events.json"):
        for modes in read(WORK/fname).values():
            for ev in modes.values():
                if ev["hit"]:
                    known[ev["smiles"]]=ev["key"]
    for item in read(WORK/"replica_blind.json").values():
        for ev in item["arms"].values():
            if ev["native"]:
                known[ev["smiles"]]=ev["candidate"]
    for s,k in known.items():
        assert metric_key(s)==k,(s,k)
    targets=dict(zip(primary["query"],primary.key))
    decisions=pd.read_csv(RESULTS/"coincidencias_por_consulta.csv")
    assert (decisions.correct==(decisions.candidate==decisions["query"].map(targets))).all()
    assert not decisions.loc[decisions["mode"].eq("withdrawn"),"correct"].any()
    targets=dict(zip(replica["query"],replica.key))
    rep=pd.read_csv(RESULTS/"replica_por_consulta.csv")
    assert (rep.correct==(rep.candidate==rep["query"].map(targets))).all()
    assert not rep.loc[rep["mode"].eq("withdrawn"),"correct"].any()
    save(RESULTS/"identity_checks.json",dict(rdkit=rdBase.rdkitVersion,unique_winners=len(known),main_rows=len(decisions),
        replicate_rows=len(rep),development=int(primary.split.eq("development").sum()),reserve=int(primary.split.eq("reserve").sum()),
        replicate=len(replica),overlapping_scaffolds=0,program=sha(HERE/"check_contracts.py")))
    print("Identidades verificadas",len(known),"con",len(decisions)+len(rep),"filas de evaluación",flush=True)


def catalogue_scope():
    """Measure which tested interventions could touch an identity hidden from the train-only channel."""
    import requests
    from common import LOOKUP
    from metric_key import metric_key
    root=WORK.parent/"r79_v589_core_v1"
    targets=pd.read_csv(WORK/"truth.csv").set_index("query")
    targets=targets[targets.split.eq("reserve")]
    masked_keys=set(read(WORK/"mask.json")["train_only"]["keys"])
    hidden=targets[targets.key.isin(masked_keys)]
    pool=pd.read_parquet(root/"pool_meta.parquet",columns=["pid","mass","smiles","key"])
    anno=pd.read_csv(root/"pool_popularity.csv",usecols=["pool_row","inchikey14","pubchem_cid"])
    assert np.array_equal(pool.pid,anno.pool_row) and np.array_equal(pool.key,anno.inchikey14)
    lookup=pd.read_parquet(LOOKUP).set_index("normalized_smiles").metric_key
    pool["metric"]=pool.smiles.map(lookup).fillna(pool.key)
    pool["cid"]=pd.to_numeric(anno.pubchem_cid,errors="coerce")
    entries=pool[pool.metric.isin(masked_keys)]
    links=entries[entries.cid.gt(0)].copy()
    cids=sorted(set(links.cid.astype(int)))
    raw=WORK/"catalogue_pubchem.json"
    if not raw.exists() and cids:
        url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"+",".join(map(str,cids))+"/property/ConnectivitySMILES,InChIKey/JSON"
        response=requests.get(url,timeout=35)
        response.raise_for_status()
        save(raw,response.json())
    verified=set()
    if raw.exists():
        for r in read(raw)["PropertyTable"]["Properties"]:
            k=metric_key(r.get("ConnectivitySMILES",r.get("CanonicalSMILES","")))
            if k in set(links.loc[links.cid.eq(int(r["CID"])),"metric"]):
                verified.add(k)
    active=set()
    for bank in ("independent","dual"):
        active.update(q for q,m in read(WORK/f"{bank}_policy.json").items() if m["open"]["native"])
    probes=pd.read_parquet(WORK/"queries.parquet",columns=["molecule_id","precursor_mz","adduct"])
    probes=probes[probes.molecule_id.isin(active)].copy()
    probes["mass"]=probes.precursor_mz+np.where(probes.adduct.eq("[M-H]-"),1.007276,-1.007276)
    masses=entries.mass.to_numpy()
    nearby={q for q,p in zip(probes.molecule_id,probes.mass) if np.any(np.abs(masses-p)<=p*10.e-6+.0021)}
    save(RESULTS/"catalogue_scope.json",dict(masked_from_train=len(hidden),masked_queries_with_native_hit=len(set(hidden.index)&active),
         annotated_cid_keys=int(hidden.key.isin(set(links.metric)).sum()),confirmed_cid_keys=int(hidden.key.isin(verified).sum()),
         public_stores_open=True,active_queries=len(active),active_queries_near_any_masked_structure=sorted(nearby),
         pubchem=sha(raw) if raw.exists() else None,affects_mask=False))
    print("Cobertura de la máscara",len(hidden),len(verified),len(nearby),flush=True)


def explain_isomers():
    primary=pd.read_csv(RESULTS/"coincidencias_por_consulta.csv")
    replica=pd.read_csv(RESULTS/"replica_por_consulta.csv")
    spectral=read(WORK/"independent_events.json")
    primary=primary[primary.stage.eq("independent")].rename(columns={"exact":"has_reference"})
    spectra=pd.read_parquet(MB,columns=["inchikey","name"])
    spectra["key"]=spectra.inchikey.str[:14]
    def names(key):
        return spectra.loc[spectra.key.eq(key),"name"].dropna().drop_duplicates().head(3).tolist()
    cases=[]
    for label,frame in [("principal",primary),("replica",replica)]:
        bad=frame[frame["mode"].eq("open")&frame.native&~frame.correct]
        for r in bad.itertuples():
            entry=dict(panel=label,query=r.query,true_key=r.key,candidate=r.candidate,source=r.source,
                       true_names=names(r.key),candidate_names=names(r.candidate),exact_reference=bool(r.has_reference),
                       same_formula=bool(r.same_formula),probability=r.probability,accepted=bool(r.model),strict=bool(r.strict))
            if label=="principal":
                entry["fragmentation"]=spectral[r.query]["open"]["features"]
            cases.append(entry)
    assert len({r['query'] for r in cases})==len(cases)
    save(RESULTS/"isomer_errors.json",dict(open_independent_cases=cases,reference_names_from="MassBank name field grouped by InChIKey connectivity",
        primary=sha(RESULTS/"coincidencias_por_consulta.csv"),replica=sha(RESULTS/"replica_por_consulta.csv"),
        missing_reference=sum(not entry["exact_reference"] for entry in cases)))
    print("Isómeros analizados en condición abierta",len(cases),flush=True)


def visible_coverage():
    """Check library opportunities in the unlabeled example file, using no competition labels or IDs for prediction."""
    from collections import defaultdict
    from common import ROOT
    from search import search_one,summarize
    data=ROOT/"data/test.parquet"
    visible=pd.read_parquet(data)
    scans=defaultdict(list)
    fingerprints=set()
    for r in visible.itertuples():
        mz,intensity=peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        fingerprints.update((fingerprint(mz,intensity),fingerprint(*peaks(r.ms2_mzs,r.ms2_normalized_intensities))))
        mode=1 if "pos" in r.ionization_mode.lower() else -1
        scans[r.molecule_id].append((r.precursor_mz,mode,mz,intensity,r.adduct))
    key=key_reader()
    observed=np.sort(visible.precursor_mz.unique())
    out={}
    for stage in ("independent","dual"):
        bank,prec,copies=reference_bank(stage,observed,fingerprints,key)
        has_ref=has_fragment_match=hits=0
        best=0.
        for views in scans.values():
            candidates,available=search_one(views,bank,prec,key)
            has_ref+=bool(available)
            has_fragment_match+=bool(candidates)
            best=max(best,max((item[0] for v in candidates.values() for item in v),default=0.))
            hits+=summarize(candidates,set(),len(views),copies)["hit"]
        out[stage]=dict(with_reference_in_precursor_and_polarity=has_ref,with_four_matched_and_cosine_at_least_025=has_fragment_match,
                        hits=hits,best_cosine_with_four_peaks=best,duplicate_library_spectra=len(copies))
    official=ROOT/"research/r74_v589_audit/public_run/apex_extlib_audit.json"
    record=read(official)
    save(RESULTS/"visible_coverage.json",dict(queries=len(scans),spectra=len(visible),instruments=sorted(visible.instrument_type.unique()),
        banks=out,unlabeled_visible_examples=True,hidden_score_measured=False,visible=sha(data),published_overlay=record,
        published_audit=sha(official),same_hit_count_as_public_commit=record["hits"]==out["dual"]["hits"]))
    print("Ejemplos visibles",len(scans),out,flush=True)


def verify_complete_lists():
    """Independently recompute official identities and ranks from the actual SMILES in each list."""
    from functools import lru_cache
    from rdkit import rdBase
    from metric_key import metric_key,reciprocal_rank
    assert rdBase.rdkitVersion=="2026.03.3"
    source=read(RESULTS/"core_receipt.json")
    basepath=WORK/f"remote_v{source['version']}/r94_base.csv"
    assert sha(basepath)==source["base"]
    lists=pd.read_csv(basepath,keep_default_na=False).set_index("molecule_id").smiles
    path=RESULTS/"comparacion_lider_por_consulta.csv"
    assert sha(path)==read(RESULTS/"challenger_metrics.json")["per_query"]
    rows=pd.read_csv(path)
    policies={bank:read(WORK/f"{bank}_policy.json") for bank in ("independent","dual")}
    key=lru_cache(maxsize=None)(metric_key)
    count=0
    for r in rows.itertuples():
        original=[s for s in lists[r.query].split(";") if s]
        decision=policies[r.stage][r.query][r.mode]
        for arm in ("base","native","strict","model","paired"):
            allow=r.paired_allow if arm=="paired" else decision.get(arm,False)
            output=original
            if allow and r.library_max<.9:
                chosen=decision["smiles"]
                output=([chosen]+list(filter(lambda s:s!=chosen,original)))[:25]
            rank=getattr(r,arm)
            rr=reciprocal_rank([key(s) for s in output],r.key)
            assert rr==(1./rank if rank else 0.),(r.query,r.stage,r.mode,arm,rank,rr)
            count+=1
    save(RESULTS/"complete_rank_checks.json",dict(molecules=len(lists),distinct_smiles=key.cache_info().currsize,
        lists_scored_directly=count,rdkit=rdBase.rdkitVersion,base=source["base"],paired=sha(path)))
    print("Listas verificadas mediante SMILES originales",count,flush=True)


def original():
    raw="".join(read(NOTEBOOK)["cells"][24]["source"])
    import hashlib
    receipt=read(EXP/"r80_v589_polarity/recovery_v1.json")
    assert hashlib.sha256(raw.encode()).hexdigest()==receipt["native_cell24"]
    tree=ast.parse(raw)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
    calc=next(n for n in ast.walk(main) if isinstance(n,ast.FunctionDef) and n.name=="calc_cosine")
    namespace={"np":np}
    exec(textwrap.dedent(ast.get_source_segment(raw,calc)),namespace)
    exec(ast.get_source_segment(raw,main),namespace)
    return namespace["calc_cosine"],namespace[main.name]


def compare_cosine(calc):
    rng=np.random.default_rng(94)
    for j in range(210):
        q=np.sort(rng.uniform(40,360,36))
        r=np.sort(np.r_[q[:20]+rng.uniform(-.020,.020,20),rng.uniform(42,350,17)])
        a,b=rng.uniform(.001,1,36),rng.uniform(.001,1,37)
        if j%3==0:
            a[:]=b[:]=1.
        x=match(q,a,r,b,360.,360.)
        native=calc(q,a,r,b)
        assert abs(x[0]-native[0])<1e-12 and x[1]==native[1]


def setup_inputs(stage,folder,masses,dups,probes):
    inp=folder/"input"
    mb_dir=inp/"massbank"
    mb_dir.mkdir(parents=True)
    mb=pd.read_parquet(MB)
    if stage=="independent":
        mb=mb.loc[massbank_rows().index]
        mb=mb[~mb.spectrum_id.isin(dups)]
    sign=np.where(mb.ion_mode.astype(str).str.lower().str.contains("pos"),1,-1)
    mb=mb[in_window((mb.exact_mass+sign*1.007276).to_numpy(),masses)]
    mb.to_parquet(mb_dir/"spectra.parquet",index=False)
    if stage=="dual":
        h=pd.read_parquet(HATA/"ext_meta.parquet")
        chosen=h[in_window(h.precursor_mz.to_numpy(),masses)]
        hd=inp/"hata"
        hd.mkdir()
        chosen.reset_index(drop=True).to_parquet(hd/"ext_meta.parquet",index=False)
        assert "exact_mass" not in pd.read_parquet(HATA/"ext_mass.parquet").columns
        for field in ("ext_mz.npy","ext_in.npy"):
            np.save(hd/field,np.load(HATA/field,mmap_mode="r")[chosen.index])
    probes.to_parquet(inp/"test.parquet",index=False)
    return inp


def validate(stage,core=False):
    calc,entry=original()
    compare_cosine(calc)
    plan=read(RESULTS/"panel.json")
    exact_keys=key_reader()
    pred=read(WORK/f"{stage}_policy.json")
    all_scans,fps,observed=observations(stage)
    bank,prec,dups=reference_bank(stage,observed,fps,exact_keys)
    assert len(dups)==read(RESULTS/f"{stage}_search.json")["duplicate_records"]
    truth=pd.read_csv(WORK/"truth.csv").set_index("query").loc[sorted(pred),"key"]
    probes=pd.read_parquet(WORK/"queries.parquet")
    probes=probes[probes.molecule_id.isin(truth.index)]
    duplicate_refs={r[5]:r for r in bank if r[5] in dups}
    own_copies=0
    for q,records in probes.groupby("molecule_id"):
        winner=pred[q]["open"]
        if not winner.get("copy"):
            continue
        p,_,m,i,_,_,_=duplicate_refs[winner["reference"]]
        clipped=m<=p+.5
        ref_fps={fingerprint(m,i),fingerprint(m[clipped],i[clipped])}
        own={fingerprint(m,i) for _,_,m,i,_ in all_scans[q]}
        own.update(fingerprint(*peaks(rec.ms2_mzs,rec.ms2_normalized_intensities)) for rec in records.itertuples())
        own_copies+=bool(ref_fps&own)
    have={}
    for q,target in truth.items():
        found=set()
        for p,s,*_ in all_scans[q]:
            tol=p*1.e-5+.002
            for j in range(prec.searchsorted(p-tol),prec.searchsorted(p+tol,side="right")):
                if bank[j][1]==s:
                    found.add(exact_keys(bank[j][4]))
        have[q]=target in found
    save(WORK/f"{stage}_exact_presence.json",have)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder=Path(tmp)
        inp=setup_inputs(stage,folder,np.sort(probes.precursor_mz.unique()),dups,probes)
        if core:
            receipt=read(RESULTS/"core_receipt.json")
            remote=WORK/f"remote_v{receipt['version']}"
            base=pd.read_csv(remote/"r94_base.csv",dtype=str,keep_default_na=False).set_index("molecule_id")
            ev=pd.read_parquet(remote/"frozen_candidate_evidence.parquet",columns=["molecule_id","library_max"])
            ev.to_parquet(folder/"frozen_candidate_evidence.parquet",index=False)
            confidence=ev.groupby("molecule_id",sort=False).library_max.first().to_dict()
        else:
            base=pd.DataFrame({"smiles":["C"]*len(truth)},index=truth.index).rename_axis("molecule_id")
            confidence={}
        base.to_csv(folder/"submission.csv",lineterminator="\n")
        log=io.StringIO()
        with redirect_stdout(log):
            entry(str(folder),str(inp))
        assert "SUCCESS:" in log.getvalue() and "loading error:" not in log.getvalue()
        out=pd.read_csv(folder/"submission.csv",dtype=str,keep_default_na=False).set_index("molecule_id").smiles
        counts=read(folder/"apex_extlib_audit.json")
        hits=0
        for q,seq in base.smiles.items():
            a=pred[q]["open"]
            expected=seq.split(";")
            if a["native"] and float(confidence.get(q,0))<.9:
                hits+=1
                expected=([a["smiles"]]+[s for s in expected if s!=a["smiles"]])[:25]
            assert out[q]==";".join(expected),(stage,q,out[q],expected)
        assert hits==counts["hits"] and len(out)==plan["reserve"]
    suffix="native_final" if core else "native_search"
    save(RESULTS/f"{stage}_{suffix}.json",dict(rows=len(out),native_counts=counts,identical_smiles=True,
        synthetic_cosine_checks=210,exact_presence=sha(WORK/f"{stage}_exact_presence.json"),present=sum(have.values()),
        duplicate_records_detected=len(dups),duplicate_records_excluded=len(dups) if stage=="independent" else 0,
        winning_references_duplicating_own_query=own_copies,program=sha(HERE/"check_contracts.py")))
    print(stage,suffix,counts,"con referencia disponible",sum(have.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["independent","dual","labels","catalogue","isomers","visible","ranks"])
    p.add_argument("--core",action="store_true")
    a=p.parse_args()
    if a.stage=="labels":
        verify_labels()
    elif a.stage=="ranks":
        verify_complete_lists()
    elif a.stage=="visible":
        visible_coverage()
    elif a.stage=="isomers":
        explain_isomers()
    elif a.stage=="catalogue":
        catalogue_scope()
    else:
        validate(a.stage,a.core)

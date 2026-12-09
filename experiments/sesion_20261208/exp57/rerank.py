"""Measure whether adjusted forward intensities recover extra structures over the native Exp19 rule."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

os.environ.setdefault("NUMBA_CACHE_DIR",str(Path(__file__).resolve().parent/"numba_cache"))
from learn import HERE,ROOT,features,digest
from prepare import PANELS,blind_queries,metadata_catalogue
from sim_core import compare_rows,prepare_scan,consensus,PROTON
from score_blind import leaders
from compare import apply,key,rank,summarize


def freeze():
    model_file=HERE/"intensity.joblib"
    assert digest(model_file)==json.loads((HERE/"learning.json").read_bytes())["training_model_sha256"]
    models=joblib.load(model_file)
    bank=ROOT/"exp19/catalogue_cache/bank_validation"
    receipt=json.loads((bank/"bank.json").read_bytes())
    assert all(digest(bank/k)==v for k,v in receipt["sha256"].items())
    offs=np.load(bank/"offset.npy",mmap_mode="r")
    mz=np.load(bank/"mz_centi.npy",mmap_mode="r")
    weights=np.load(bank/"weights.npy",mmap_mode="r")
    meta=metadata_catalogue()
    selpath=ROOT/"exp19/run/selection.json"
    assert digest(selpath)==json.loads((ROOT/"exp19/run/inference_freeze.json").read_bytes())["selection_sha256"]
    sel=json.loads(selpath.read_bytes())
    stamps={}
    for panel,src in PANELS.items():
        source=ROOT/"exp19/run/blind"/panel
        cert=json.loads((source.parent/"prediction_freeze.json").read_bytes())["panels"][panel]["files"]
        for n in ("fresh_ranked.parquet","isdb_ranked.parquet"):
            assert digest(source/n)==cert[n]
        fresh=pd.read_parquet(source/"fresh_ranked.parquet")
        isdb=pd.read_parquet(source/"isdb_ranked.parquet")
        base_heads=leaders(isdb)
        lookup=dict(zip(fresh.smiles,fresh.metric_key))
        queries,_=blind_queries(panel)
        acq=pd.read_parquet(src/"blind/casmi_blind_panel.parquet")
        views=defaultdict(list)
        for r in acq[acq.adduct.eq("[M+H]+")].itertuples():
            obs=prepare_scan(r.precursor_mz,r.ms2_mzs,r.ms2_normalized_intensities)
            v=r.collision_energy_ev
            energy=float(np.median(np.asarray(v,dtype=float))) if v is not None and np.asarray(v).size else np.nan
            if len(obs[0]):
                views[r.molecule_id].append((energy,obs))
        scores=[]
        for mid,indices in sel[panel].items():
            if not indices:continue
            masses=meta.mass[indices]
            span=[slice(offs[i],offs[i+1]) for i in indices]
            coords=[mz[s].astype(float)/100 for s in span]
            ws=[np.asarray(weights[s]) for s in span]
            offsets=np.r_[0,np.cumsum([len(w) for w in ws])].astype(np.int64)
            assert np.all(np.diff(offsets)>0)
            fullmz=np.concatenate(coords)
            ids=np.arange(len(indices),dtype=np.int64)
            width=np.diff(offsets)
            native=np.concatenate(ws)
            vals=np.zeros((3,len(indices)))
            querymass=queries[mid][0]
            templ=np.vstack([features(m,w,mass,np.nan) for m,w,mass in zip(coords,ws,masses)])
            for energy,(query_m,query_w) in views[mid]:
                templ[:,5]=energy
                cutoff=querymass+PROTON-1.5
                vals[0]+=compare_rows(ids,offsets,fullmz,native,query_m,query_w,cutoff)
                for j,model in enumerate(models,1):
                    pred=np.maximum(0.,model.predict(templ))
                    norm=np.sqrt(np.add.reduceat(pred**2,offsets[:-1])).clip(min=1e-12)
                    adjusted=native+pred/np.repeat(norm,width)
                    vals[j]+=compare_rows(ids,offsets,fullmz,adjusted,query_m,query_w,cutoff)
            assert len(views[mid])==len(queries[mid][1]["pos"])
            vals/=len(views[mid])
            for i,row in enumerate(indices):
                smi=meta.smiles[row]
                scores.append((mid,smi,lookup[smi],*vals[:,i]))
        data=pd.DataFrame(scores,columns=["molecule_id","smiles","metric_key","native","adapted","null"])
        baseline=fresh.set_index(["molecule_id","metric_key"]).score.sort_index()
        native=data.groupby(["molecule_id","metric_key"]).native.max().sort_index()
        assert native.index.equals(baseline.index)
        np.testing.assert_allclose(native,baseline,atol=1e-12,rtol=1e-9)
        ranked={}
        output={mid:{} for mid in queries}
        for arm in ("native","adapted","null"):
            z=data[["molecule_id","metric_key","smiles",arm]].rename(columns={arm:"score"})
            z=z.sort_values(["score","smiles"],ascending=[False,True]).drop_duplicates(["molecule_id","metric_key"])
            z["rank_high"]=z.groupby("molecule_id").score.rank(ascending=False,method="max")
            z["rank_low"]=z.groupby("molecule_id").score.rank(ascending=False,method="min")
            ranked[arm]=z.set_index(["molecule_id","metric_key"]).rank_high
            lead=leaders(z)
            tail=consensus(isdb,z)
            tail["metric_key"]=tail.smiles.map(lambda s:lookup.get(s) or key(s))
            ordered=tail.sort_values(["rank","metric_key"])
            shared={m:[t.metric_key.tolist() for _,t in part.groupby("rank")] for m,part in ordered.groupby("molecule_id")}
            for m in queries:
                pick=lead[m]["metric_key"] if m in lead and m in base_heads and lead[m]["metric_key"]==base_heads[m]["metric_key"] else None
                output[m][arm]={"ice":pick,"tail":shared.get(m,[])}
        ranks=HERE/f"{panel}_ranks.parquet"
        pd.DataFrame(ranked).reset_index().to_parquet(ranks,index=False)
        path=HERE/f"{panel}_blind.json"
        path.write_text(json.dumps(output),encoding="utf8")
        stamps[panel]={"predictions":digest(path),"ranks":digest(ranks),"candidates":len(data),"spectra":sum(map(len,views.values()))}
        print(panel,stamps[panel],flush=True)
    (HERE/"prediction_freeze.json").write_text(json.dumps({"sources":stamps,"regressor":digest(model_file),"code":digest(Path(__file__))},indent=2),encoding="utf8")


def evaluate():
    from features import PANELS as MAPPING
    seal=json.loads((HERE/"prediction_freeze.json").read_bytes())
    train=set(json.loads((HERE/"train_keys.json").read_bytes()))
    results={}
    for panel,(src,rp) in MAPPING.items():
        ref=json.loads((ROOT/"exp49/wide"/f"{panel}_lists.json").read_bytes())
        p=HERE/f"{panel}_blind.json"
        assert digest(p)==seal["sources"][panel]["predictions"]
        pred=json.loads(p.read_bytes())
        labels=pd.read_json(ROOT/src/"labels.json").set_index("molecule_id")
        base=pd.read_csv(ROOT/rp/"replay_ranked.csv",keep_default_na=False).set_index("molecule_id").smiles
        catalog=pd.read_parquet(ROOT/rp/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        known=dict(zip(catalog.smiles,catalog.metric_key))
        rr=pd.read_parquet(HERE/f"{panel}_ranks.parquet").set_index(["molecule_id","metric_key"])
        rows=[]
        for mid,arms in pred.items():
            old=[known[s] if s in known else key(s) for s in base[mid].split(";") if s]
            truth=labels.at[mid,"truth_metric_key"]
            exposure=labels.at[mid,"smiles"]
            from rdkit import Chem
            raw=Chem.MolToInchiKey(Chem.MolFromSmiles(exposure)).split("-")[0]
            if raw in train:raise ValueError("Direct identity overlap with the adapter training cohort")
            for arm,record in arms.items():
                final=apply(old,record,"ice_tail")
                if arm=="native" and final!=ref[mid]:
                    raise ValueError(f"Native Exp19 parity failed for {panel} {mid}")
                rank_value=rr.at[(mid,truth),arm] if (mid,truth) in rr.index else None
                rows.append(dict(mid=mid,name=labels.at[mid,"name"],arm=arm,original_rank=rank(ref[mid],truth),
                        final_rank=rank(final,truth),insertions=int(final!=ref[mid]),forward_rank=rank_value))
        df=pd.DataFrame(rows)
        df.to_csv(HERE/f"{panel}_pairs.csv",index=False)
        for arm,g in df.groupby("arm"):
            m=summarize(g)
            m["forward_top1"]=int(g.forward_rank.eq(1).sum())
            m["forward_top25"]=int(g.forward_rank.le(25).sum())
            m["forward_truth_in_window"]=int(g.forward_rank.notna().sum())
            m["heads_gained"]=g[g.original_rank.ne(1)&g.final_rank.eq(1)].name.tolist()
            m["heads_lost"]=g[g.original_rank.eq(1)&g.final_rank.ne(1)].name.tolist()
            m["rescued_names"]=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist()
            results.setdefault(panel,{})[arm]=m
    (HERE/"results.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__=="__main__":
    if len(sys.argv)==1 or sys.argv[1]=="freeze":
        with threadpool_limits(limits=3):
            freeze()
    if len(sys.argv)==1 or sys.argv[1]=="evaluate":
        sys.path.insert(0,str(ROOT/"exp49"))
        evaluate()

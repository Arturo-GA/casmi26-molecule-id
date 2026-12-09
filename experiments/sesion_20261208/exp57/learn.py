"""Fit a calibrated peak-intensity predictor on Enveda-180 and freeze its natural-product check."""
from functools import lru_cache
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from cohort import HERE,ROOT,digest
sys.path.insert(0,str(ROOT/"exp19"))
from prepare import RUNTIME
from run import merge_profiles
from sim_core import prepare_scan,compare_rows
sys.path.insert(0,str(ROOT/"exp23"))
from scaffold_sensitivity import family


def features(mz,w,mass,energy):
    # All features are observable from the hypothesis, simulation, and acquisition metadata.
    order=np.argsort(-w,kind="stable")
    ranks=np.empty(len(w),dtype=np.float32)
    ranks[order]=np.arange(1,len(w)+1)
    ce=float(energy) if energy is not None and np.isfinite(energy) else np.nan
    return np.column_stack((w,ranks,mz,mz/max(mass,1),mass+1.0072764666-mz,
                            np.full(len(w),ce),np.full(len(w),mass))).astype(np.float32)


def target(mz,obs,intensity):
    bounds=np.searchsorted(obs,mz-.02),np.searchsorted(obs,mz+.02,side="right")
    return np.array([np.max(intensity[a:b]) if a!=b else 0. for a,b in zip(*bounds)],dtype=np.float32)


def normalized(x):
    return x/max(np.linalg.norm(x),1e-12)


def fit():
    rng=np.random.default_rng(57071)
    structures={}
    for name,cert in json.loads((HERE/"simulations.json").read_bytes())["files"].items():
        path=HERE/"profiles"/name
        assert digest(path)==cert["output"]
        structures.update(json.loads(path.read_bytes()))
    raw=pd.read_parquet(HERE/"training_spectra.parquet")
    cohort=json.loads((HERE/"cohort.json").read_bytes())
    assert digest(HERE/"training_spectra.parquet")==cohort["selection"]
    roots=raw[["inchikey14","ingest_lib","normalized_smiles"]].drop_duplicates("inchikey14")
    hold=raw[raw.ingest_lib.eq("enveda-np-examples")]
    absent={family(s) for s in hold.normalized_smiles.unique()}
    blocked=set(hold.inchikey14)
    blocked.update(roots.loc[roots.normalized_smiles.map(lru_cache(None)(family)).isin(absent),"inchikey14"])
    # Acyclic standardization uses the project's generic scaffold definition.
    @lru_cache(None)
    def predicted(s):
        if not structures.get(s):return None
        mol=Chem.MolFromSmiles(s)
        if mol is None:return None
        mass=Descriptors.ExactMolWt(mol)
        m,w=merge_profiles(structures[s],mass)
        return (m,w,mass) if len(m)>=3 else None
    xtr,ytr,ntr,ptr,wtr=[],[],[],[],[]
    held=[]
    for row in raw.itertuples():
        training=row.ingest_lib=="enveda-180"
        if training and row.inchikey14 in blocked:continue
        pred=predicted(row.normalized_smiles)
        if pred is None:continue
        mz,w,mass=pred
        if abs(row.precursor_mz-mass-1.0072764666)>max(.02,mass*25e-6):continue
        obs,intensity=prepare_scan(row.precursor_mz,row.ms2_mzs,row.ms2_normalized_intensities)
        if not len(obs):continue
        x=features(mz,w,mass,row.energy)
        y=target(mz,obs,intensity)
        if training:
            xtr.append(x);ytr.append(y);ptr.append(rng.permutation(y))
            wtr.append(np.full(len(y),1/len(y)))
            ntr.append(row.inchikey14)
        else:
            held.append((row.inchikey14,x,mz,w,obs,intensity,mass))
    assert set(ntr).isdisjoint(k for k,*_ in held)
    x=np.vstack(xtr)
    models=[]
    for y in (ytr,ptr):
        with threadpool_limits(limits=3):
            model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,max_depth=4,l2_regularization=1.,
                 min_samples_leaf=80,learning_rate=.07,early_stopping=False,random_state=57071)
            model.fit(x,np.concatenate(y),sample_weight=np.concatenate(wtr)*len(x)/len(y))
        models.append(model)
    model_path=HERE/"intensity.joblib"
    joblib.dump(models,model_path)
    # Evaluate once per scan, then give every structure equal weight.
    stats=[]
    with threadpool_limits(limits=3):
        for k,x,mz,w,obs,ints,mass in held:
            sw=[w]+[normalized(w+normalized(np.maximum(0,model.predict(x)))) for model in models]
            row=[compare_rows(np.array([0]),np.array([0,len(w)]),mz,v,obs,ints,mass+1.0072764666-1.5)[0] for v in sw]
            stats.append((k,*row))
    frame=pd.DataFrame(stats,columns=["identity","native","adapted","null"])
    means=frame.groupby("identity")[["native","adapted","null"]].mean()
    delta=means.adapted-means.native
    rs=np.random.default_rng(57023).integers(len(means),size=(3000,len(means)))
    report={"training_scans":len(ntr),"training_structures":len(set(ntr)),"peaks":len(xtr) and len(np.vstack(xtr)),
            "holdout_scans":len(held),"holdout_structures":len(means),"mean_heldout_cosines":means.mean().to_dict(),
            "delta_ci95":np.quantile(delta.to_numpy()[rs].mean(1),[.025,.975]).tolist(),
            "holdout_scaffolds":len(absent),"training_model_sha256":digest(model_path),
            "cohort":cohort["selection"],"sims":digest(HERE/"simulations.json"),"code":digest(Path(__file__))}
    frame.to_csv(HERE/"enveda_validation.csv",index=False)
    (HERE/"learning.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    (HERE/"train_keys.json").write_text(json.dumps(sorted(set(ntr))),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    fit()

"""Measure how much of the true-spectrum gain depends on the recorded collision energy."""
from pathlib import Path
import json
import os
os.environ.setdefault("NUMBA_CACHE_DIR",str(Path(__file__).resolve().parent/"numba_cache"))

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from threadpoolctl import threadpool_limits

from learn import HERE,digest,features,normalized,merge_profiles,prepare_scan,compare_rows
from scaffold_sensitivity import family


def run():
    cert=json.loads((HERE/"learning.json").read_bytes())
    assert digest(HERE/"intensity.joblib")==cert["training_model_sha256"]
    model=joblib.load(HERE/"intensity.joblib")[0]
    sims={}
    for n,v in json.loads((HERE/"simulations.json").read_bytes())["files"].items():
        p=HERE/"profiles"/n
        assert digest(p)==v["output"]
        sims.update(json.loads(p.read_bytes()))
    df=pd.read_parquet(HERE/"training_spectra.parquet").query("ingest_lib == 'enveda-np-examples'")
    rows=[]
    for k,g in df.groupby("inchikey14"):
        s=g.iloc[0].normalized_smiles
        mass=Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
        coords,weights=merge_profiles(sims[s],mass)
        scaffold=family(s)
        energies=g.energy.to_numpy()
        for ix,scan in enumerate(g.itertuples()):
            if abs(scan.precursor_mz-mass-1.0072764666)>max(.02,mass*25e-6):
                continue
            q,y=prepare_scan(scan.precursor_mz,scan.ms2_mzs,scan.ms2_normalized_intensities)
            if not len(q) or len(coords)<3:
                continue
            def score(amplitudes):
                return compare_rows(np.array([0]),np.array([0,len(coords)]),coords,amplitudes,q,y,mass+1.0072764666-1.5)[0]
            values={"native":score(weights)}
            for arm,ev in (("recorded",scan.energy),("missing",np.nan),("reversed",energies[len(g)-ix-1])):
                x=features(coords,weights,mass,ev)
                adapted=normalized(weights+normalized(np.maximum(0.,model.predict(x))))
                values[arm]=score(adapted)
            rows.append(dict(identity=k,scaffold=scaffold,distinct_energy=np.isfinite(energies).all() and len(set(energies))>1,**values))
    data=pd.DataFrame(rows)
    original=pd.read_csv(HERE/"enveda_validation.csv")
    native=data.groupby("identity").native.mean().sort_index()
    recorded=data.groupby("identity").recorded.mean().sort_index()
    np.testing.assert_allclose(native,original.groupby("identity").native.mean().sort_index(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(recorded,original.groupby("identity").adapted.mean().sort_index(),rtol=0,atol=1e-12)
    out={}
    for name,g in (("all",data),("distinct_observed_energies",data[data.distinct_energy])):
        avg=g.groupby(["identity","scaffold"])[["native","recorded","missing","reversed"]].mean().reset_index()
        rows={}
        for arm in ["native","recorded","missing","reversed"]:
            avg["difference"]=avg.recorded-avg[arm]
            group=avg.groupby("scaffold").difference
            sums,counts=group.sum().to_numpy(),group.size().to_numpy()
            picks=np.random.default_rng(57085).integers(len(sums),size=(3000,len(sums)))
            ci=np.quantile(sums[picks].sum(1)/counts[picks].sum(1),[.025,.975]).tolist()
            rows[arm]=dict(mean=float(avg[arm].mean()),recorded_minus_arm=float(avg.difference.mean()),ci95_family=ci)
        out[name]=dict(scans=len(g),identities=len(avg),scaffolds=avg.scaffold.nunique(),arms=rows)
    (HERE/"energy_ablation.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        run()

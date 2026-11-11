from pathlib import Path
import json
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
proj=here.parents[1]


def profile(path):
    q=pd.read_parquet(path)
    stats={}
    for col in q:
        if col in ("ms2_mzs","ms2_normalized_intensities"):
            lens=q[col].map(len)
            stats[col]=dict(missing=int(q[col].isna().sum()),length_min=int(lens.min()),length_max=int(lens.max()),length_median=float(lens.median()))
        else:
            v=q[col].astype(str).value_counts()
            stats[col]=dict(missing=int(q[col].isna().sum()),distinct=len(v),levels={str(k):int(n) for k,n in v.items()} if len(v)<=15 else {})
    prof=[]
    for _,g in q.groupby("molecule_id"):
        ces=[tuple(map(float,ce)) for ce in g.collision_energy_ev]
        same=set(ces)
        prof.append(dict(multiadduct=g.adduct.nunique()>1,bipolar=g.ionization_mode.nunique()>1,
                         mixed=any(len(ce)>1 for ce in ces),mixed_and_40=any(len(ce)>1 and np.mean(ce)==40 for ce in ces) and (40.,) in same,
                         multiple_single=len({ce[0] for ce in ces if len(ce)==1})>=2))
    return dict(queries=len(prof),spectra=len(q),fields=stats,conditions={k:int(sum(x[k] for x in prof)) for k in prof[0]})


d={"r74":profile(here.parent/"r69_fresh_mass_confirmation/panel/queries.parquet"),"local_public_test":profile(proj/"data/test.parquet")}
(here/"column_profile.json").write_text(json.dumps(d,indent=2),encoding="utf8")
print({k:v["conditions"] for k,v in d.items()})

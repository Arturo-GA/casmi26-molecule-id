"""Run the archived V589 spectrum metadata encoder on actual public field values."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[1]
paths=[root/"experiments/r48_public_base_transfer/cache/public_bundle/features.py",
       root/"experiments/r74_v589_amine_transfer/run/v80/features.py"]
hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
assert len(set(hashes))==1
spec=importlib.util.spec_from_file_location("v589_features",paths[0])
features=importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)
q=pd.read_parquet(root/"data/test.parquet",columns=["adduct","molecule_id","precursor_mz","collision_energy_ev","ionization_mode"])
rows=[]
for adduct,g in q.groupby("adduct"):
    x=g.iloc[0]
    def metadata(ad,ce):
        return features.metadata(x.precursor_mz,ad,x.ionization_mode,ce)
    meta,token=metadata(adduct,x.collision_energy_ev)
    assert np.array_equal(metadata(adduct,[20,40,60])[0],metadata(adduct,[40])[0])
    rows.append(dict(adduct=adduct,code=int(token),spectra=len(g),molecules=g.molecule_id.nunique()))
report=dict(source_sha256=hashes[0],rows=rows,formate_alias_code=metadata("[M+FA-H]-",[40])[1],
            ce_mean_collision_verified=True)
(here/"feature_contract.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print(rows)

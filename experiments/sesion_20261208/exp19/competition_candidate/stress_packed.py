"""Exercise the empty-window and many-view cases suggested in public topic 756912."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from build import HERE,ROOT,digest
from pack_release import OUT,notebook,write


def run():
    modules,source,bank=notebook("validation")
    os.environ.setdefault("NUMBA_CACHE_DIR",str(OUT/"numba_cache"))
    cases={
        "heavy_many_views":([],1159.,16),
        "above_catalogue":(["[M+H]+"],4000.,1),
        "negative_neutral_mass":(["[M+H]+"],.8,1),
        "sodium_only":(["[M+Na]+"],389.,3),
    }
    kinds=["[M+H]+","[M-H]-","[M+Na]+","[M+K]+","[M+NH4]+","[M+H-H2O]+","[M+Cl]-",
           "[M+FA-H]-","[2M+H]+","[2M-H]-"]
    with TemporaryDirectory(dir=OUT) as d:
        stage=Path(d)
        (stage/"kaggle").mkdir()
        for name,body in modules.items():
            ((stage/"kaggle" if name=="casmi26_retrieval.py" else stage)/name).write_text(body,encoding="utf8")
        sys.path.insert(0,str(stage))
        import runtime
        from packed_entry import run_packed
        reports={}
        for name,selected in (("mixed",list(cases)),("no_protonated_views",["sodium_only"])):
            folder=stage/name
            folder.mkdir()
            scans=[]
            for mid in selected:
                adducts,precursor,n=cases[mid]
                adducts=adducts or kinds
                for i in range(n):
                    scans.append(dict(molecule_id=mid,spectrum_id=f"{mid}_{i}",precursor_mz=precursor+.001*i,
                                      adduct=adducts[i%len(adducts)],ms2_mzs=np.arange(49.,249.,2.3),
                                      ms2_normalized_intensities=np.linspace(100.,1.,87)))
            frame=pd.DataFrame(scans)
            assert all(len(m)==len(y) for m,y in zip(frame.ms2_mzs,frame.ms2_normalized_intensities,strict=True))
            query=folder/"query.parquet"
            frame.to_parquet(query,index=False)
            base=folder/"base.csv"
            pd.DataFrame({"molecule_id":selected,"smiles":["CCO"]*len(selected)}).to_csv(base,index=False)
            args=SimpleNamespace(query=query,base=base,lotus=ROOT/"exp01/data",repo=stage,
                                 ice_structure_data=ROOT/"exp01/data/ice",ice_package=bank,tail=True,output=folder/"output")
            run_packed(args,vars(runtime),False)
            receipt=json.loads((args.output/"receipt.json").read_bytes())
            assert receipt["output_sha256"]==digest(base) and receipt["queries"]==len(selected)
            reports[name]={"queries":len(selected),"scans":len(frame),"adducts":frame.adduct.nunique(),**receipt}
        write(OUT/"stress.json",dict(tests=reports,notebook=digest(source),scope="Exp19 overlay on a completed base",
              public_source="https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756912#3551955"))


if __name__=="__main__":
    run()

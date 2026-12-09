"""Generate independent MassSpecGym ICEBERG profiles for the calibration structures."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from cohort import HERE,ROOT,digest


def run():
    import tempfile
    import os
    src=HERE/"training_spectra.parquet"
    assert digest(src)==json.loads((HERE/"cohort.json").read_bytes())["selection"]
    old=json.loads((ROOT/"exp19/run/inference_freeze.json").read_bytes())["files"]
    for rel,expected in old.items():
        if "ckpt/" in rel or rel.endswith("simulate.py"):
            assert digest(ROOT/rel)==expected
    structures=sorted(pd.read_parquet(src,columns=["normalized_smiles"]).normalized_smiles.unique().tolist())
    package=ROOT/"exp01/competition_candidate/audit"
    profile_folder=HERE/"profiles"
    profile_folder.mkdir(exist_ok=True)
    receipts={}
    for i in range(0,len(structures),450):
        batch=structures[i:i+450]
        inp=profile_folder/f"batch_{i:04}.json"
        out=profile_folder/f"profile_{i:04}.json"
        inp.write_text(json.dumps(batch),encoding="utf8")
        if not out.exists():
            temp=out.with_suffix(".part")
            command=[sys.executable,"-B",str(ROOT/"exp09/runtime/simulate.py"),str(package),str(inp),str(temp),
                     str(package/"site"),"cuda:0","2400"]
            with (profile_folder/f"log_{i:04}.txt").open("w",encoding="utf8") as f:
                subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
            assert set(json.loads(temp.read_bytes()))==set(batch)
            temp.replace(out)
        profiles=json.loads(out.read_bytes())
        assert set(profiles)==set(batch)
        receipts[out.name]={"input":digest(inp),"output":digest(out),"available":sum(v is not None for v in profiles.values()),"asked":len(batch)}
        print(out.name,receipts[out.name]["available"],"/",len(batch),flush=True)
    (HERE/"simulations.json").write_text(json.dumps({"cohort":digest(src),"code":digest(Path(__file__)),"files":receipts},indent=2),encoding="utf8")


if __name__=="__main__":
    run()

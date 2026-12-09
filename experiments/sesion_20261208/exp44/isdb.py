"""Score precisely the same blinded ions in the separate public positive ISDB catalogue."""
import json
import numpy as np

from project import HERE,ROOT,H_ION,NA_ION,NA,PROTON,projection,top25,sha,write
from run import read_lotus,score_profiles


def predict():
    directory=HERE/"isdb"
    directory.mkdir(exist_ok=True)
    catalogue=ROOT/"exp01/data/lotus_pos"
    bank=read_lotus(catalogue)
    locked=json.loads((HERE/"freeze.json").read_bytes())
    assert locked["code"]==sha(HERE/"project.py")
    receipt=dict(protocol=sha(HERE/"ISDB.md"),code=sha(HERE/"isdb.py"),original=sha(HERE/"freeze.json"),
                 bank={p.name:sha(p) for p in catalogue.iterdir() if p.is_file()},panels={})
    for source,stamp in locked["panels"].items():
        blind=HERE/f"{source}_blind.json"
        assert sha(blind)==stamp["blind"]
        groups=json.loads(blind.read_bytes())
        first=json.loads((HERE/f"{source}_scores.json").read_bytes())
        assert sha(HERE/f"{source}_scores.json")==stamp["scores"]
        masses={mid:float(np.median([v[0]-(PROTON if ion==H_ION else NA) for ion,scans in g.items() for v in scans]))
                for mid,g in groups.items()}
        output={}
        for mid,g in sorted(groups.items()):
            mass=masses[mid]
            rows=bank.window(mass)
            rows=rows[bank.offset[rows+1]>bank.offset[rows]]
            h=[(pre,np.asarray(mz),np.asarray(w)) for pre,mz,w in g[H_ION]]
            n=g[NA_ION]
            donor=first[mid]["donor"]
            def score(scans):
                return score_profiles(mass,scans,bank.offset,bank.mz,bank.weight,rows)
            primary=score(h)
            rankings={"proton":top25(rows,primary,bank.smiles)}
            evidence={}
            for arm,scans in (("coherent",projection(h,n,"coherent")),("direct",projection(h,n,"direct")),
                    ("translated",projection(h,n,"translated")),
                    ("donor",projection(h,groups[donor][NA_ION],"coherent",mass-masses[donor]))):
                evidence[arm]=[len(scan[1]) for scan in scans]
                rankings[arm]=top25(rows,(primary+score(scans))/2 if scans else primary,bank.smiles)
            assert evidence==first[mid]["evidence"]
            output[mid]=dict(rows=len(rows),donor=donor,evidence=evidence,rankings=rankings)
        target=directory/f"{source}_scores.json"
        write(target,output)
        receipt["panels"][source]=dict(blind=sha(blind),scores=sha(target),queries=len(groups))
        print(source,len(groups),flush=True)
    write(directory/"freeze.json",receipt)


if __name__=="__main__":
    predict()

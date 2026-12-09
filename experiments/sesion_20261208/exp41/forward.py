"""Score the sealed physical groups against the original or donor spectrum."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp37"))
from confirm import PANELS,WEIGHTS,batch_queries,dump,key,merge_profiles,score_profiles,sha


def run():
    path=HERE/"groups_freeze.json"
    receipt=json.loads(path.read_bytes())
    assert receipt["protocol"]==sha(HERE/"PROTOCOL.md") and receipt["code"]==sha(HERE/"prepare.py")
    items=set()
    data={}
    for panel,(source,_) in PANELS.items():
        file=HERE/f"{panel}_groups.json"
        query=ROOT/source/"blind/casmi_blind_panel.parquet"
        assert receipt["panels"][panel]==dict(groups=sha(file),query=sha(query))
        calls=json.loads(file.read_bytes())
        for proposals in calls.values():
            for rec in proposals.values():
                if rec["group"]:
                    items.update(rec["group"])
                    items.update(rec["rivals"])
        data[panel]=(calls,batch_queries(query))
    old=ROOT/"exp37"
    previous=json.loads((old/"prediction_freeze.json").read_bytes())
    known={}
    reused={}
    for name,stamp in previous["profiles"].items():
        assert stamp["weights"]==WEIGHTS and sha(old/name)==stamp["output"]
        known.update({s:v for s,v in json.loads((old/name).read_bytes()).items() if s in items and v is not None})
        reused[name]=stamp["output"]
    missing=sorted(items-set(known))
    package=ROOT/"exp01/competition_candidate/audit"
    assert all(sha(package/"ckpt"/name)==h for name,h in WEIGHTS.items())
    runner=ROOT/"exp09/runtime/simulate.py"
    assert all(v["runner"]==sha(runner) for v in previous["profiles"].values())
    files={}
    for i in range(0,len(missing),1400):
        src=HERE/f"batch_{i}.json"
        out=HERE/f"profiles_{i}.json"
        dump(src,missing[i:i+1400])
        stamp=out.with_suffix(".receipt.json")
        if not stamp.exists():
            tmp=out.with_suffix(".partial.json")
            with (HERE/f"ice_{i}.log").open("wb") as log:
                subprocess.run([sys.executable,"-B",str(runner),str(package),str(src),str(tmp),str(package/"site"),
                                "cuda:0","3600"],check=True,stdout=log,stderr=subprocess.STDOUT)
            assert set(json.loads(tmp.read_bytes()))==set(missing[i:i+1400])
            tmp.replace(out)
            dump(stamp,dict(input=sha(src),output=sha(out),runner=sha(runner)))
        files[out.name]=json.loads(stamp.read_bytes())
        assert files[out.name]==dict(input=sha(src),output=sha(out),runner=sha(runner))
        known.update(json.loads(out.read_bytes()))
    outputs={}
    for panel,(calls,spectra) in data.items():
        guessed={}
        for mid,arms in calls.items():
            guessed[mid]={}
            for arm,rec in arms.items():
                obs=spectra.get(rec["query"],[])
                group=rec["group"]
                choices={}
                guesses={"complete":False,"gated":None,"forward":None}
                guessed[mid][arm]=guesses
                if not obs or not group:
                    continue
                mass=float(np.median([v[0] for v in obs]))
                complete=True
                for s in dict.fromkeys([*group,*rec["rivals"]]):
                    raw=known[s]
                    if raw is None:
                        complete=False
                        break
                    mz,w=merge_profiles(raw,mass)
                    if not len(mz):
                        complete=False
                        break
                    score=float(score_profiles(mass,obs,np.array([0,len(mz)]),mz,w,np.array([0]))[0])
                    k=key(s)
                    if not k:
                        complete=False
                        break
                    saved=choices.setdefault(k,{"score":0.,"fp":None})
                    saved["score"]=max(saved["score"],score)
                    if s in group:
                        saved["fp"]=min(group[s],saved["fp"] or group[s])
                if not complete:
                    continue
                guesses.update(complete=True,scores=choices)
                strongest=max(v["score"] for v in choices.values())
                keys=[k for k,v in choices.items() if v["score"]==strongest]
                if strongest<=0 or len(keys)!=1:
                    continue
                winner=keys[0]
                position=choices[winner]["fp"]
                if position is not None:
                    guesses.update(forward=winner,gated=winner if position<=max(1,int(np.ceil(len(group)/4))) else None)
        out=HERE/f"{panel}_pred.json"
        dump(out,guessed)
        outputs[panel]=sha(out)
    dump(HERE/"freeze.json",dict(groups=sha(path),code=sha(__file__),reused=reused,new_profiles=files,
                                 n=len(items),new=len(missing),usable=sum(v is not None for v in known.values()),panels=outputs))
    print(len(items),"structures,",len(missing),"new simulations",flush=True)


if __name__=="__main__":
    run()

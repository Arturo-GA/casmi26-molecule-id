"""Compare the frozen inverse and forward spectral leaders in each complete shortlist."""
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"exp09/runtime"),str(ROOT/"exp23")]
from compare import PANELS, key
from run import WEIGHTS, batch_queries, merge_profiles, score_profiles

def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,separators=(",",":"),sort_keys=True),encoding="utf-8")


def leader(rows,field):
    best=max((r[field] for r in rows),default=0)
    keys={r["key"] for r in rows if r[field]==best}
    return next(iter(keys)) if len(keys)==1 else None


def predict():
    freeze=json.loads((HERE/"shortlist_freeze.json").read_bytes())
    assert freeze["protocol"]==sha(HERE/"PROTOCOL.md") and freeze["code"]==sha(HERE/"shortlist.py")
    runner=ROOT/"exp09/runtime/simulate.py"
    package=ROOT/"exp01/competition_candidate/audit"
    assert all(sha(package/"ckpt"/name)==h for name,h in WEIGHTS.items())
    panels={}
    targets=set()
    for panel,(source,_) in PANELS.items():
        lists=HERE/f"{panel}_short.json"
        assert sha(lists)==freeze["panels"][panel]["short"]
        q=batch_queries(ROOT/source/"blind/casmi_blind_panel.parquet")
        shorts=json.loads(lists.read_bytes())
        for mid,arms in shorts.items():
            if q[mid]:
                for rows in arms.values():
                    targets.update(r["smi"] for r in rows)
        panels[panel]=(q,shorts)
    profiles={}
    manifest={}
    items=sorted(targets)
    for base in range(0,len(items),1500):
        inputs=HERE/f"batch_{base}.json"
        out=HERE/f"profiles_{base}.json"
        dump(inputs,items[base:base+1500])
        receipt=out.with_suffix(".receipt.json")
        if not receipt.exists():
            tmp=out.with_suffix(".partial.json")
            with (HERE/f"ice_{base}.log").open("wb") as log:
                subprocess.run([sys.executable,"-B",str(runner),str(package),str(inputs),str(tmp),
                                str(package/"site"),"cuda:0","3600"],stdout=log,stderr=subprocess.STDOUT,check=True)
            if set(json.loads(tmp.read_bytes()))!=set(items[base:base+1500]):
                raise ValueError("Incomplete simulation batch")
            tmp.replace(out)
            dump(receipt,dict(input=sha(inputs),output=sha(out),runner=sha(runner),weights=WEIGHTS))
        rec=json.loads(receipt.read_bytes())
        assert rec==dict(input=sha(inputs),output=sha(out),runner=sha(runner),weights=WEIGHTS)
        manifest[out.name]=rec
        profiles.update(json.loads(out.read_bytes()))
    for panel,(scans,shorts) in panels.items():
        calls={}
        for mid,arms in shorts.items():
            views=scans[mid]
            mass=float(np.median([v[0] for v in views])) if views else None
            @lru_cache(None)
            def similarity(s):
                if not views or not profiles.get(s):
                    return None
                mz,w=merge_profiles(profiles[s],mass)
                if not len(mz):
                    return None
                return float(score_profiles(mass,views,np.array([0,len(mz)]),mz,w,np.array([0]))[0])
            calls[mid]={}
            for channel,rows in arms.items():
                mapped=[dict(key=key(r["smi"]),inverse=r["score"],forward=similarity(r["smi"]),smi=r["smi"])
                        for r in rows]
                inv=leader(mapped,"inverse")
                complete=bool(mapped) and all(v["key"] and v["forward"] is not None for v in mapped)
                front=leader(mapped,"forward") if complete and max(r["forward"] for r in mapped)>0 else None
                calls[mid][channel]=dict(inverse=inv,agreed=inv if inv==front else None,forward=front,
                                         complete=complete,rivals=mapped)
        dump(HERE/f"{panel}_decisions.json",calls)
    dump(HERE/"prediction_freeze.json", dict(shorts=sha(HERE/"shortlist_freeze.json"),code=sha(__file__),
         profiles=manifest,targets=len(targets),triplets=sum(v is not None for v in profiles.values()),
         output={p:sha(HERE/f"{p}_decisions.json") for p in panels}))
    print(len(targets),"simulated",sum(v is not None for v in profiles.values()),flush=True)


if __name__=="__main__":
    predict()

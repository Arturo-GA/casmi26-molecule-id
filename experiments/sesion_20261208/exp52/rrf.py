"""Independent reciprocal-rank fusion of existing CASMI evidence."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"exp49"))
from features import sha, key, PANELS
from compare import rank, summarize


def best(scores, allowed):
    if not allowed:
        return None
    peak = max(scores[k] for k in allowed)
    win = [k for k in allowed if abs(scores[k]-peak)<1e-12]
    return win[0] if len(win)==1 else None


def build():
    rng = np.random.default_rng(52012)
    receipt = {}
    cached = lru_cache(None)(key)
    for panel, (_, folder) in PANELS.items():
        d = ROOT / folder
        engine = d/"e004_candidate_inputs.json"
        assert sha(engine) == json.loads((d/"e004_verification.json").read_bytes())["hashes"][engine.name]
        e2 = json.loads(engine.read_bytes())["engine2"]
        ev = pd.read_parquet(d/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        known = dict(zip(ev.smiles,ev.metric_key))
        basepath = ROOT/"exp49/wide"/f"{panel}_lists.json"
        assert sha(basepath) == json.loads((basepath.parent/"feature_freeze.json").read_bytes())["panels"][panel]["lists"]
        base = json.loads(basepath.read_bytes())
        scores = ROOT/"exp19/run/blind"/panel
        prereg = json.loads((scores.parent/"prediction_freeze.json").read_bytes())["panels"][panel]["files"]
        fwd = []
        for name in ["fresh","isdb"]:
            src = scores/f"{name}_ranked.parquet"
            assert sha(src) == prereg[src.name]
            z = pd.read_parquet(src)
            fwd.append({mid:dict(zip(g.metric_key,g.rank_high)) for mid,g in z[z.score.gt(0)&z.rank_high.le(100)].groupby("molecule_id")})
        rows = []
        for mid, native in sorted(base.items()):
            e = {}
            for s in e2[mid]["smiles"]:
                k = known.get(s) or cached(s)
                if k and k not in e:
                    e[k] = len(e)+1
            nt = {}
            for i,k in enumerate(native,1):
                if k: nt.setdefault(k,i)
            ice,isdb = [f.get(mid,{}) for f in fwd]
            unique = sorted(set(nt)|set(e)|set(ice)|set(isdb))
            rec = {k: [nt.get(k,0),e.get(k,0),ice.get(k,0),isdb.get(k,0)] for k in unique}
            donor = dict(rec)
            for bucket in (lambda r:1<=r<=5, lambda r:r>5, lambda r:r==0):
                subset = [k for k in unique if bucket(rec[k][0])]
                for k,j in zip(subset,rng.permutation(subset)):
                    donor[k] = rec[k][:2]+rec[j][2:]
            for offset in (10,60):
                for arm, info, weights in [("all",rec,(1,1)), ("no_fwd",rec,(1,0)),
                                           ("no_engine",rec,(0,1)), ("permuted",donor,(1,1))]:
                    score = {}
                    for k,ranks in info.items():
                        n,v,i,s = [((offset+1)/(offset+r) if r else 0) for r in ranks]
                        score[k] = n+weights[0]*v+weights[1]*(i+s)/2
                    head = best(score,list(dict.fromkeys(k for k in native[:5] if k)))
                    if head and native and (head == native[0] or score[head] <= score.get(native[0],0)+1e-12):
                        head = None
                    pool = [k for k in unique if not info[k][0] and info[k][1] and any(info[k][2:])]
                    tail = best(score,pool)
                    if tail and (len(native)>=25 and score[tail]<=score.get(native[24],0)+1e-12):
                        tail = None
                    rows.append(dict(mid=mid,offset=offset,arm=arm,head=head,tail=tail,
                                     eligible_tail=pool if arm=="all" and offset==10 else []))
        path = HERE/f"{panel}_decisions.json"
        path.write_text(json.dumps(rows),encoding="utf8")
        receipt[panel] = {"decisions":sha(path),"engine2":sha(engine),"base":sha(basepath)}
        print(panel,len(rows),flush=True)
    (HERE/"freeze.json").write_text(json.dumps({"panels":receipt,"code":sha(Path(__file__)),"protocol":sha(HERE/"PROTOCOL.md")},indent=2),encoding="utf8")


def evaluate():
    totals = {}
    pairs = []
    for panel,(src,_) in PANELS.items():
        stamp = json.loads((HERE/"freeze.json").read_bytes())["panels"][panel]
        path = HERE/f"{panel}_decisions.json"
        basepath = ROOT/"exp49/wide"/f"{panel}_lists.json"
        assert sha(path)==stamp["decisions"] and sha(basepath)==stamp["base"]
        base = json.loads(basepath.read_bytes())
        gold = pd.read_json(ROOT/src/"labels.json").set_index("molecule_id")
        for row in json.loads(path.read_bytes()):
            mid=row["mid"]
            old=base[mid]
            truth=gold.at[mid,"truth_metric_key"]
            head=row["head"]
            first=old.copy()
            if head:
                pos=old.index(head)
                first=[head,*old[:pos],*old[pos+1:]]
            new=first[:24]+[row["tail"]] if row["tail"] else first
            pairs.append(dict(panel=panel,mid=mid,name=gold.at[mid,"name"],arm=row["arm"],offset=row["offset"],
                              original_rank=rank(old,truth),final_rank=rank(new,truth),insertions=int(old!=new),
                              head_changed=bool(head),tail_added=bool(row["tail"]),reachable=truth in row["eligible_tail"]))
    df=pd.DataFrame(pairs)
    df.to_csv(HERE/"pairs.csv",index=False)
    for (panel,offset,arm),g in df.groupby(["panel","offset","arm"]):
        s=summarize(g)
        s.update(head_moves=int(g.head_changed.sum()),tail_moves=int(g.tail_added.sum()),
                 reachable=int(g.reachable.sum()) if offset==10 and arm=="all" else None,
                 gains=g[g.original_rank.ne(1)&g.final_rank.eq(1)].name.tolist(),
                 losses=g[g.original_rank.eq(1)&g.final_rank.ne(1)].name.tolist(),
                 rescues=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist())
        totals.setdefault(panel,{}).setdefault(str(offset),{})[arm]=s
    (HERE/"results.json").write_text(json.dumps(totals,indent=2),encoding="utf8")


if __name__=="__main__":
    build()
    evaluate()

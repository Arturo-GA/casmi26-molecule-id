"""Paired scores for the physical-group experiment, after prediction freeze."""
import json
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"exp23"),str(ROOT/"exp37")]
from compare import PANELS, apply, key, rank, summarize
from confirm import sha


def evaluate():
    stamp=json.loads((HERE/"freeze.json").read_bytes())
    assert sha(HERE/"forward.py")==stamp["code"] and sha(HERE/"groups_freeze.json")==stamp["groups"]
    results={}
    for panel,(source,replay) in PANELS.items():
        source,replay=ROOT/source,ROOT/replay
        calls=HERE/f"{panel}_pred.json"
        assert sha(calls)==stamp["panels"][panel]
        pred=json.loads(calls.read_bytes())
        ref=json.loads((ROOT/"exp23"/f"{panel}_blind.json").read_bytes())
        receipt=json.loads((replay/"replay_audit.json").read_bytes())
        assert sha(replay/"replay_ranked.csv")==receipt["final_sha"]
        labels=pd.read_json(source/"labels.json").set_index("molecule_id")
        known=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        lookup=dict(zip(known.smiles,known.metric_key))
        pairs=[]
        for mid,ss in pd.read_csv(replay/"replay_ranked.csv",keep_default_na=False).itertuples(index=False):
            original=[lookup[s] if s in lookup else key(s) for s in ss.split(";") if s]
            t=labels.at[mid,"truth_metric_key"]
            for comparison,base in (("base",original),("ice",apply(original,ref[mid],"ice_tail"))):
                for channel,p in pred[mid].items():
                    scores=p.get("scores",{})
                    has=t in scores and scores[t]["fp"] is not None
                    ice_rank=1+sum(v["score"]>scores[t]["score"] for v in scores.values()) if has else 0
                    for rule in ("gated","forward"):
                        vote=p[rule]
                        new=base[:24]+[vote] if vote and vote not in base else base
                        pairs.append(dict(molecule_id=mid,name=labels.at[mid,"name"],comparator=comparison,
                            channel=channel,rule=rule,vote=bool(vote),exact=vote==t,complete=p["complete"],
                            truth_in_group=bool(has),ice_rank=ice_rank,fp_rank=scores[t]["fp"] if has else 0,
                            original_rank=rank(base,t),final_rank=rank(new,t),insertions=int(new!=base)))
        df=pd.DataFrame(pairs)
        df.to_csv(HERE/f"{panel}_pairs.csv",index=False)
        results[panel]={}
        for (comp,channel,rule),g in df.groupby(["comparator","channel","rule"]):
            stats=summarize(g)
            stats.update(votes=int(g.vote.sum()),exact=int(g.exact.sum()),complete=int(g.complete.sum()),
                         true_in_complete=int(g.truth_in_group.sum()),
                         misses_in_complete=g[g.truth_in_group&g.original_rank.eq(0)].name.tolist(),
                         rescues=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist(),
                         losses=g[g.original_rank.gt(0)&g.final_rank.eq(0)].name.tolist())
            results[panel].setdefault(comp,{}).setdefault(channel,{})[rule]=stats
        print(panel,results[panel]["ice"]["real"]["gated"],flush=True)
    (HERE/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    evaluate()

"""Score frozen ring predictions and measure the shortlist ceiling after unblinding."""
import json
from pathlib import Path
import sys

import pandas as pd

from confirm import HERE, ROOT, PANELS, key, sha
from compare import apply, rank, summarize
sys.path.insert(0,str(ROOT/"exp36"))
from generate import join, split_smiles


def score():
    freeze=json.loads((HERE/"prediction_freeze.json").read_bytes())
    shortlist=json.loads((HERE/"shortlist_freeze.json").read_bytes())
    assert sha(HERE/"shortlist_freeze.json")==freeze["shorts"] and sha(HERE/"confirm.py")==freeze["code"]
    result={}
    for panel,(source,native) in PANELS.items():
        csv=ROOT/native/"replay_ranked.csv"
        assert sha(csv)==shortlist["panels"][panel]["base"]
        assert sha(HERE/f"{panel}_decisions.json")==freeze["output"][panel]
        assert sha(HERE/f"{panel}_ranks.parquet")==shortlist["panels"][panel]["ranks"]
        assert sha(HERE/f"{panel}_short.json")==shortlist["panels"][panel]["short"]
        calls=json.loads((HERE/f"{panel}_decisions.json").read_bytes())
        candidates=json.loads((HERE/f"{panel}_short.json").read_bytes())
        raw=pd.read_parquet(HERE/f"{panel}_ranks.parquet")
        groups={mid:g for mid,g in raw.groupby("molecule_id")}
        blind=json.loads((ROOT/"exp23"/f"{panel}_blind.json").read_bytes())
        truth=pd.read_json(ROOT/source/"labels.json").set_index("molecule_id")
        known=pd.read_parquet(ROOT/native/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        lookup=dict(zip(known.smiles,known.metric_key))
        rows=[]
        for mid,ss in pd.read_csv(csv,keep_default_na=False).itertuples(index=False):
            original=[lookup[s] if s in lookup else key(s) for s in ss.split(";") if s]
            target=truth.at[mid,"truth_metric_key"]
            parts=split_smiles(truth.at[mid,"smiles"])
            smi=join(parts[0],parts[1]) if parts else None
            group=groups.get(mid)
            for channel,col in (("real","score"),("donor","donor")):
                data=calls[mid].get(channel,{})
                window_rank=0
                found=group[group.smiles.eq(smi)] if group is not None and smi else None
                if found is not None and len(found) and pd.notna(found.iloc[0][col]):
                    assert len(found)==1 and key(smi)==target
                    window_rank=int((group[col]>found.iloc[0][col]).sum())+1
                origin_rows=candidates[mid].get(channel,[])
                in_short=any(r["key"]==target and src["source"]=="rings"
                             for r,src in zip(data.get("rivals",[]),origin_rows,strict=True))
                for source_name,base in (("base",original),("ice",apply(original,blind[mid],"ice_tail"))):
                    for rule in ("inverse","agreed"):
                        vote=data.get(rule)
                        final=base[:24]+[vote] if vote and vote not in base else base
                        rows.append(dict(molecule_id=mid,name=truth.at[mid,"name"],source=source_name,
                             control=channel,rule=rule,original_rank=rank(base,target),final_rank=rank(final,target),
                             insertions=int(final!=base),vote=bool(vote),direct_correct=vote==target,
                             truth_in_ring_shortlist=in_short,raw_rank=window_rank))
        df=pd.DataFrame(rows)
        df.to_csv(HERE/f"{panel}_pairs.csv",index=False)
        result[panel]={}
        for (source_name,origin,policy),g in df.groupby(["source","control","rule"]):
            st=summarize(g)
            st.update(votes=int(g.vote.sum()),exact=int(g.direct_correct.sum()),
                      original_misses_in_ring_top12=g[g.original_rank.eq(0)&g.truth_in_ring_shortlist].name.tolist(),
                      rescues=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist(),
                      losses=g[g.original_rank.gt(0)&g.final_rank.eq(0)].name.tolist())
            result[panel].setdefault(source_name,{}).setdefault(origin,{})[policy]=st
        print(panel,result[panel]["ice"]["real"]["agreed"],flush=True)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    score()

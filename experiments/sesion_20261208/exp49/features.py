"""Build an unlabeled feature table from independently frozen CASMI score channels."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp23"))
from compare import PANELS,apply,key

FAMILIES=["forward","inverse","flare","dreams","analog_increment"]


def sha(path):
    with path.open("rb") as f: return file_digest(f,"sha256").hexdigest()


def votes(frame,limit,score=None,rank=None,positive=False):
    if rank:
        v=frame[["molecule_id","metric_key",rank]].rename(columns={rank:"rank"})
    else:
        v=frame[["molecule_id","metric_key",score]].dropna().copy()
        if positive: v=v[v[score]>0]
        v=v.groupby(["molecule_id","metric_key"],as_index=False)[score].max()
        v["rank"]=v.groupby("molecule_id")[score].rank(method="max",ascending=False)
    v=v[v["rank"].between(1,limit)].copy()
    v["vote"]=np.log((1+limit)/v["rank"])/np.log(1+limit)
    return v.set_index(["molecule_id","metric_key"]).vote


def build(limit=10):
    assert limit in (10,25)
    output=HERE if limit==10 else HERE/"wide"
    output.mkdir(exist_ok=True)
    receipt={"protocol":sha(HERE/"PROTOCOL.md"),"features":sha(Path(__file__)),"panels":{}}
    for panel,(_,replay) in PANELS.items():
        source={}
        def verify(path,expected=None):
            value=sha(path)
            if expected and value!=expected: raise ValueError(f"Unverified signal {path}")
            source[path.relative_to(ROOT).as_posix()]=value
            return path
        def read(path): return json.loads(path.read_bytes())
        scores=ROOT/"exp19/run/blind"/panel
        cert=read(scores.parent/"prediction_freeze.json")["panels"][panel]["files"]
        channels={}
        for arm,name in [("ice","fresh"),("isdb","isdb")]:
            f=scores/f"{name}_ranked.parquet"
            df=pd.read_parquet(verify(f,cert[f.name]))
            channels[arm]=votes(df[df.score>0],limit,rank="rank_high")
        folder=ROOT/"exp11/results/retrieval/msg-aug"
        f=folder/f"{panel}_ranked.parquet"
        channels["mist"]=votes(pd.read_parquet(verify(f,read(folder/f"{panel}_agreement_receipt.json")[f.name])),limit,rank="rank_hi")
        f=ROOT/"exp24"/f"{panel}_scores.parquet"
        verify(f,read(f.parent/"prediction_freeze.json")["outputs"][f.name])
        channels["sequence"]=votes(pd.read_parquet(f),limit,score="relative")
        f=ROOT/"exp32/corrected"/f"{panel}_dense_scores.json"
        raw=read(verify(f,read(f.parent/"prediction_freeze.json")["scores"][f.name]))
        fl=pd.DataFrame([(mid,k,v[0]) for mid,b in raw.items() for k,v in b.items() if v[0] is not None],
                        columns=["molecule_id","metric_key","direct"])
        channels["flare"]=votes(fl,limit,score="direct")
        prefix="dreams" if limit==10 else "dreams_wide"
        f=HERE/f"{prefix}_{panel}.parquet"
        dataset=read(HERE/f"{prefix}_manifest.json")["panels"][panel]
        verify(f,dataset["output"] if limit==10 else dataset["output_sha256"])
        channels["dreams"]=votes(pd.read_parquet(f),limit,rank="rank_high")
        f=ROOT/"exp31"/f"{panel}_blind.parquet"
        analog=pd.read_parquet(verify(f,read(f.parent/"freeze.json")["files"][f.name]))
        channels["analog"]=votes(analog,limit,score="analogs")
        channels["without_analog"]=votes(analog,limit,score="signals")
        replay=ROOT/replay
        path=replay/"replay_ranked.csv"
        base=pd.read_csv(verify(path,read(replay/"replay_audit.json")["final_sha"]),keep_default_na=False)
        ev=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        known=dict(zip(ev.smiles,ev.metric_key))
        ref=read(verify(ROOT/"exp23"/f"{panel}_blind.json",read(ROOT/"exp23"/f"{panel}_freeze.json")["predictions"]))
        rows=[]
        originals={}
        for mid,ss in base.itertuples(index=False):
            original=[known[s] if s in known else key(s) for s in ss.split(";") if s]
            lst=apply(original,ref[mid],"ice_tail")
            originals[mid]=lst
            ranks={}
            for r,k in enumerate(lst,1):
                if k: ranks.setdefault(k,r)
            rows.extend((mid,k,r) for k,r in ranks.items())
        native=pd.DataFrame(rows,columns=["molecule_id","metric_key","native_rank"]).set_index(["molecule_id","metric_key"])
        df=pd.concat([native,pd.DataFrame(channels)],axis=1).fillna(0)
        if set(df.index.get_level_values(0))!=set(originals) or not df.index.is_unique: raise ValueError("Bad candidate join")
        df["forward"]=(df.ice+df.isdb)/2
        df["inverse"]=(df.mist+df.sequence)/2
        df["analog_increment"]=np.maximum(df.analog-df.without_analog,0)
        df=df[(df.native_rank>0)|(df[FAMILIES].max(axis=1)>0)].sort_index().reset_index()
        df.native_rank=df.native_rank.astype(int)
        out=output/f"{panel}_features.parquet"
        df.to_parquet(out,index=False)
        tokens=output/f"{panel}_lists.json"
        tokens.write_text(json.dumps(originals,sort_keys=True),encoding="utf8")
        receipt["panels"][panel]=dict(inputs=source,output=sha(out),lists=sha(tokens),rows=len(df))
        print(panel,len(df),"rows",flush=True)
    (output/"feature_freeze.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    build(int(sys.argv[1]) if len(sys.argv)>1 else 10)

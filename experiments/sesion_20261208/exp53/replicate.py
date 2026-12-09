"""Evaluate the published FRNet head on fixed high-ranking structures."""
import ast
from functools import lru_cache
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp49"))
from features import PANELS,sha,key
from compare import summarize,rank

NOTEBOOK=next((ROOT/"research_wide/leaders_1208/r23").glob("*.ipynb"))
DOCS=ROOT/"research_wide/catalogue_inputs/natural_products.parquet"
official=lru_cache(None)(key)


def read(path):
    return json.loads(path.read_bytes())


def notebook_functions():
    cells=read(NOTEBOOK)["cells"]
    source="".join(cells[35]["source"])
    # Definitions only. All computation and writes from the extracted cells run below.
    tree=ast.parse(source[:source.index("_f3_audit = dict")])
    scope={"np":np,"pd":pd}
    exec(compile(tree,str(NOTEBOOK),"exec"),scope)
    tree=ast.parse("".join(cells[41]["source"]))
    definitions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"knowledge","candidate_matrix","apply","promote","head_from_views"}]
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(NOTEBOOK),"exec"),scope)
    coef=next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Assign)
              and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="_nh")
    assert sha(DOCS)==coef["knowledge_sha"]
    weights=HERE/"assets"
    with ZipFile(next(weights.glob("*.zip"))) as z:
        for file,expected in [*scope["_F3_PIN"].items(),*scope["_F3_MODELS"]]:
            p=weights/file
            if not p.exists():
                p.write_bytes(z.read(file))
            assert sha(p)==expected
    ff,nets,_=scope["_f3_load"](weights)
    return scope,ff,nets,coef


def original(panel):
    if panel=="mfsa":
        d=ROOT/"exp29"
        q=d/"blind/casmi_blind_panel.parquet"
        seed=read(ROOT/"exp49/mfsa/decisions.json")["native"]
        s=pd.read_parquet(d/"local_control/full1_pool_ranked.parquet",columns=["metric_key","source_smiles"])
        tails=pd.read_parquet(d/"exp19_full/tails.parquet")
        mapping=dict(zip(s.metric_key,s.source_smiles))
        mapping.update(zip(tails.metric_key,tails.smiles))
        for smi in read(d/"exp19_full/heads.json").values():
            mapping[official(smi)]=smi
        smiles={mid:[mapping[k] for k in keys] for mid,keys in seed.items()}
        return q,smiles,{},read(ROOT/"exp49/mfsa/freeze.json")["donors"]
    panel_src,replay=map(lambda s:ROOT/s,PANELS[panel])
    q=panel_src/"blind/casmi_blind_panel.parquet"
    assert sha(q)==read(replay/"replay_audit.json")["query_sha"]
    top=ROOT/"exp19/competition_candidate/parity"/f"{panel}_head_tail.csv"
    assert sha(top)==read(ROOT/"exp23"/f"{panel}_official.json")["policies"]["ice_tail"]["lists_sha256"]
    old=pd.read_csv(top,keep_default_na=False).set_index("molecule_id").smiles.to_dict()
    ev=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["molecule_id","library_max"])
    lib=ev.groupby("molecule_id").library_max.max().to_dict()
    snap=pd.read_csv(replay/"submission_pre_n1c.csv",keep_default_na=False).set_index("molecule_id").smiles
    base=pd.read_csv(replay/"replay_ranked.csv",keep_default_na=False).set_index("molecule_id").smiles
    guard={mid:(lib.get(mid,0)>=.8 or official(snap[mid].split(";")[0])!=official(base[mid].split(";")[0])) for mid in old}
    donor={m:v["donor"] for m,v in read(ROOT/"exp43"/f"{panel}_donors.json").items()}
    return q,{m:[s for s in ss.split(";") if s] for m,ss in old.items()},guard,donor


def freeze():
    torch.set_num_threads(2)
    scope,ff,nets,cfg=notebook_functions()
    docs=scope["knowledge"](pd.read_parquet(DOCS,columns=["scorer_key","kingdoms","n_organisms","n_references"]))
    def score(ss,v):
        out=[]
        for j in range(0,len(ss),8):
            values,_,_=scope["_f3_score_list"](ff,nets,v,ss[j:j+8])
            out.extend(float(z) if np.isfinite(z) else None for z in values[0])
        return out
    seals={}
    for panel in [*PANELS,"mfsa"]:
        query,smiles,guard,donor=original(panel)
        points=scope["_f3_spectra"](pd.read_parquet(query))
        proposals={}
        for mid,ss in smiles.items():
            keys=[official(s) for s in ss]
            record={"native":keys,"protected":bool(guard.get(mid,False))}
            for arm,sid in [("actual",mid),("donor",donor.get(mid))]:
                new=keys
                if keys and all(keys[:9]) and len(set(keys[:9]))==len(keys[:9]):
                    new,_=scope["head_from_views"](keys,ss[:9],points.get(sid,[]),docs,np.asarray(cfg["coef"]),cfg["options"],score)
                record[arm]=new[0] if keys and new!=keys else None
            proposals[mid]=record
        path=HERE/f"{panel}_blind.json"
        path.write_text(json.dumps(proposals),encoding="utf8")
        seals[panel]={"output":sha(path),"input":sha(query),"n":len(proposals)}
        print(panel,"frozen",len(proposals),flush=True)
    (HERE/"freeze.json").write_text(json.dumps({"sources":seals,"notebook":sha(NOTEBOOK),"code":sha(Path(__file__)),"protocol":sha(HERE/"PROTOCOL.md")},indent=2),encoding="utf8")


def evaluate():
    rows=[]
    for panel,cert in read(HERE/"freeze.json")["sources"].items():
        path=HERE/f"{panel}_blind.json"
        assert sha(path)==cert["output"]
        gold=pd.read_json(ROOT/(PANELS[panel][0] if panel!="mfsa" else "exp29")/"labels.json").set_index("molecule_id")
        for mid,rec in read(path).items():
            truth=gold.at[mid,"truth_metric_key"]
            old=rec["native"]
            for arm in ["actual","donor"]:
                for protection in (["all"] if panel=="mfsa" else ["guarded","all"]):
                    pick=rec[arm] if protection=="all" or not rec["protected"] else None
                    new=[pick]+[k for k in old if k!=pick] if pick else old
                    rows.append(dict(panel=panel,arm=arm,protection=protection,mid=mid,name=gold.at[mid,"name"],
                                     original_rank=rank(old,truth),final_rank=rank(new,truth),insertions=int(new!=old)))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/"pairs.csv",index=False)
    out={}
    for (panel,arm,rule),g in data.groupby(["panel","arm","protection"]):
        m=summarize(g)
        m["heads_gained"]=g.loc[g.final_rank.eq(1)&g.original_rank.ne(1),"name"].tolist()
        m["heads_lost"]=g.loc[g.final_rank.ne(1)&g.original_rank.eq(1),"name"].tolist()
        out.setdefault(panel,{}).setdefault(rule,{})[arm]=m
    (HERE/"results.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    freeze()
    evaluate()

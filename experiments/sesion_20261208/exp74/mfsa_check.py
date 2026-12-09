"""Confirm the published FRNet light blend on the held-aside fourth collection."""

import json
import importlib.util
from pathlib import Path
from statistics import mean
import sys

module_spec = importlib.util.spec_from_file_location("team62_models",Path(__file__).with_name("score.py"))
team = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(team)
HERE, ROOT, SOURCE = team.HERE, team.ROOT, team.SOURCE
blend_fn, old, transplant = team.blend_fn, team.old, team.transplant
import numpy as np
import pandas as pd
import torch


def blind():
    torch.set_num_threads(2)
    scope,ff,nets,_=old.notebook_functions()
    ckpt=torch.load(SOURCE/"fr_model.pt",weights_only=True,map_location="cpu")
    model=type(nets[0])(d=ckpt["args"]["d"],layers=ckpt["args"]["layers"],no_frag=ckpt["args"]["no_frag"])
    model.load_state_dict(ckpt["state"],strict=True)
    model.eval()
    folder=ROOT/"exp62/native_mfsa/blind_pubchem"
    cert=old.read(folder/"predictions_freeze.json")
    d=folder/"blind_decisions.json"
    assert old.sha(d)==cert["decisions_sha256"]
    q=ROOT/"exp29/blind/casmi_blind_panel.parquet"
    assert old.sha(q)==cert["query_sha256"]
    frame=scope["_f3_spectra"](pd.read_parquet(q))
    donors=old.read(ROOT/"exp49/mfsa/freeze.json")["donors"]
    policy=blend_fn()
    predictions={}
    for mid,decision in old.read(d).items():
        f=folder/("full1_"+mid+".json")
        assert old.sha(f) in cert["ranking_sha256"].values()
        keys=decision["all_pubchem_and_main_pool"]["base"]
        ordered=old.read(f)["all_pubchem_and_main_pool"]["ordered"]
        lookup={k:t[3] for k,t in ordered[:len(keys)]}
        assert list(lookup)==keys and all(old.official(v)==k for k,v in lookup.items())
        smiles=list(lookup.values())
        r=dict(base=keys)
        other=transplant(frame[mid],frame.get(donors.get(mid),[]))
        r["donor_covered"]=bool(other)
        for arm,v in (("real",frame[mid]),("donor",other)):
            scores=[]
            for j in range(0,len(smiles),8):
                arr,_,_=scope["_f3_score_list"](ff,[model],v,smiles[j:j+8])
                scores.extend(float(x) if np.isfinite(x) else None for x in arr[0])
            r[arm],_=policy(keys,scores,W=.75)
            zero,_=policy(keys,scores,W=0)
            assert set(r[arm])==set(keys) and r[arm][0]==keys[0] and zero==keys
        predictions[mid]=r
    out=dict(protocol=old.sha(HERE/"MFSA_PROTOCOLO.md"),source=old.sha(d),code=old.sha(HERE/"mfsa_check.py"),
             model=old.sha(SOURCE/"fr_model.pt"),rows=predictions)
    (HERE/"mfsa_blind.json").write_text(json.dumps(out),encoding="utf8")


def evaluate():
    f=HERE/"mfsa_blind.json"
    raw=old.read(f)
    assert raw["protocol"]==old.sha(HERE/"MFSA_PROTOCOLO.md")
    rows=[]
    for lab in old.read(ROOT/"exp29/labels.json"):
        mid=lab["molecule_id"]
        r=raw["rows"][mid]
        ranks={a:(r[a].index(lab["truth_metric_key"])+1 if lab["truth_metric_key"] in r[a] else 0) for a in ("base","real","donor")}
        rows.append(dict(mid=mid,name=lab["name"],covered=r["donor_covered"],**ranks,
                         changed=r["real"]!=r["base"]))
    def rr(x):
        return 1/x if x else 0.
    out=dict(n=len(rows),opportunities=sum(r["base"]>1 for r in rows),changed=sum(r["changed"] for r in rows),
             arms={a:dict(delta_mrr=mean(rr(r[a])-rr(r["base"]) for r in rows),
                          improved=sum(rr(r[a])>rr(r["base"]) for r in rows),
                          worsened=sum(rr(r[a])<rr(r["base"]) for r in rows)) for a in ("real","donor")},
             donor_covered=sum(r["covered"] for r in rows))
    (HERE/"mfsa_results.json").write_text(json.dumps(dict(summary=out,rows=rows,seal=old.sha(f)),indent=2),encoding="utf8")
    print(out)


if __name__=="__main__":
    (blind if sys.argv[1]=="blind" else evaluate)()

"""Test the CSLS candidate background correction in uniform same-formula windows."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "exp59"
sys.path.insert(0,str(EXP))
from cohort import digest, read
from fragment_features import observation, profile
from profiles import load
from sim_core import compare_rows


def bank_for(items):
    return (np.arange(len(items)), np.r_[0,np.cumsum([len(m) for m,_ in items])],
            np.concatenate([m for m,_ in items]), np.concatenate([v for _,v in items]))


def values(bank, views, target=None):
    return np.mean([compare_rows(*bank, m, v, (p if target is None else target)-1.5) for p,m,v in views],axis=0)


def penalty(bank, donor_views, target):
    background = np.array([values(bank, views, target) for views in donor_views])
    return np.sort(background,axis=0)[-10:].mean(axis=0)


def make_donors(cases):
    return sorted((np.median([scan[0] for scan in c["views"]]), c["raw"], c["formula"], c["views"]) for c in cases)


def choose(bank, donors, target, formula):
    eligible = sorted((abs(m-target), raw, views) for m,raw,f,views in donors if f!=formula and abs(m-target)>.03)[:32]
    assert len(eligible)==32
    return penalty(bank, [v for _,_,v in eligible], target)


def report(rows):
    frame=pd.DataFrame(rows)
    stats={}
    for arm in ("native","scaled","placebo"):
        rec=1 / frame[arm].where(frame[arm]<=25,float("inf"))
        orig=1 / frame.native.where(frame.native<=25,float("inf"))
        delta=rec-orig
        strata=delta.groupby(frame.formula).mean().to_numpy()
        rng=np.random.default_rng(63)
        ci=np.quantile(rng.choice(strata, size=(5000,len(strata)),replace=True).mean(axis=1),[.025,.975])
        stats[arm]=dict(top1=int((frame[arm]==1).sum()), gained=int(((frame[arm]==1)&(frame.native!=1)).sum()),
                       lost=int(((frame[arm]!=1)&(frame.native==1)).sum()), mrr=float(rec.mean()),
                       delta=float(delta.mean()), formula_ci=ci.tolist())
    return stats


def run():
    cert=read(EXP/"cohort.json")
    assert digest(EXP/"groups.json")==cert["groups_sha"] and digest(EXP/"spectra.parquet")==cert["spectra_sha"]
    groups=read(EXP/"groups.json")
    source=load()
    table=pd.read_parquet(EXP/"spectra.parquet")
    observations={i:observation(row) for i,row in zip(table.index,table.itertuples(index=False))}
    cases=[dict(raw=c["raw"], formula=f, views=[observations[i] for i in c["rows"] if observations[i] is not None])
           for f,g in groups.items() for c in g["candidates"]]
    donors=make_donors(cases)
    reference={v["raw"]:np.array(v["features"])[:,0] for v in read(EXP/"train_features.json")["cases"]}
    rows=[]
    for f,g in groups.items():
        candidates=g["candidates"]
        bank=bank_for([profile(source[c["smiles"]],c["mass"]) for c in candidates])
        target=candidates[0]["mass"]+1.007276466621
        adjust=choose(bank,donors,target,f)
        shuffled=np.roll(adjust,g["shuffle_offset"])
        for correct,c in enumerate(candidates):
            views=[observations[i] for i in c["rows"] if observations[i] is not None]
            actual=values(bank,views)
            assert np.allclose(actual,reference[c["raw"]],rtol=1e-8,atol=1e-9)
            rec=dict(formula=f,raw=c["raw"],fold=g["fold"])
            for tag,scores in (("native",actual),("scaled",2*actual-adjust),("placebo",2*actual-shuffled)):
                rec[tag]=int(np.count_nonzero(scores>=scores[correct]))
            rows.append(rec)
    stats=report(rows)
    result=dict(n=len(rows),formulas=len(groups),protocol=digest(HERE/"PROTOCOL.md"),code=digest(Path(__file__)),
                summary=stats, eligible=stats["scaled"]["mrr"]>max(stats["native"]["mrr"],stats["placebo"]["mrr"]), rows=rows)
    (HERE/"results.json").write_text(json.dumps(result),encoding="utf8")
    print(stats,"eligible",result["eligible"],flush=True)


if __name__=="__main__":
    run()

"""Finish the frozen Exp19 test by replaying the complete MFSA mass windows."""
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR",str(HERE))
print("Loading MFSA analysis modules",flush=True)
import numpy as np
import pandas as pd

import transfer
from extract import ROOT, digest, read, write
from prepare import PACKAGE, RUNTIME

OUT=HERE/"exp19_full"


def run():
    previous=read(HERE/"transfer/blinded_freeze.json")
    src=HERE/"transfer/isdb.parquet"
    assert previous["panel"]["sha256"]==digest(transfer.BLIND) and previous["artifacts"][src.name]==digest(src)
    assert previous["predictor_sha256"]==digest(HERE/"transfer.py")
    frame=pd.read_parquet(transfer.BLIND)
    records=frame.to_dict("records")
    for r in records:
        r.update(inchikey14=r["molecule_id"],normalized_smiles=None)
    groups,_=transfer.make_queries(records,transfer.REPO)
    meta=transfer.metadata_catalogue()
    wanted={}
    for mid,(mass,views) in groups.items():
        ix=meta.window(mass) if np.isfinite(mass) and "pos" in views else np.array([],dtype=int)
        wanted[mid]=ix[meta.offset[ix+1]>meta.offset[ix]].tolist()
    initial=read(HERE/"transfer/eligibility.json")
    assert all(len(v)==initial[mid]["eligible_rows"] for mid,v in wanted.items())
    src_inputs=OUT/"smiles.json"
    write(src_inputs,sorted({meta.smiles[i] for rows in wanted.values() for i in rows}))
    dst=OUT/"profiles.json"
    print("Verified complete candidate selection",len(read(src_inputs)),flush=True)
    if not dst.exists():
        tmp=dst.with_suffix(".partial.json")
        with (OUT/"gpu.log").open("wb") as log:
            subprocess.run([sys.executable,"-B",str(RUNTIME/"simulate.py"),str(PACKAGE),str(src_inputs),str(tmp),
                            str(PACKAGE/"site"),"cuda:0","1800"],stdout=log,stderr=subprocess.STDOUT,check=True)
        assert set(read(tmp))==set(read(src_inputs))
        tmp.replace(dst)
    profiles=read(dst)
    assert set(profiles)==set(read(src_inputs))
    isdb=pd.read_parquet(src)
    fresh,heads,tails,coverage=transfer.fresh_votes(groups,meta,wanted,profiles,isdb)
    old=pd.read_parquet(HERE/"transfer/fresh.parquet")
    index=["molecule_id","metric_key"]
    new=fresh[fresh.molecule_id.isin(old.molecule_id)].set_index(index).sort_index()
    old=old.set_index(index).sort_index()
    pd.testing.assert_frame_equal(new.drop(columns="score"),old.drop(columns="score"),check_exact=True)
    max_error=float((new.score-old.score).abs().max())
    np.testing.assert_allclose(new.score,old.score,rtol=1e-6,atol=1e-7)
    tails["metric_key"]=tails.smiles.map(transfer.direct_ice.canonical)
    if not (OUT/"freeze.json").exists():
        fresh.to_parquet(OUT/"fresh.parquet",index=False)
        tails.to_parquet(OUT/"tails.parquet",index=False)
        write(OUT/"heads.json",heads)
        write(OUT/"coverage.json",coverage)
        write(OUT/"freeze.json",dict(panel=previous["panel"]["sha256"],isdb=digest(src),
              code=digest(Path(__file__)),inputs=digest(src_inputs),profiles=digest(dst),
              legacy_identical_ranks=len(old),legacy_max_absolute_score_difference=max_error,
              artifacts={f:digest(OUT/f) for f in ("heads.json","fresh.parquet","tails.parquet","coverage.json")}))
    receipt=read(OUT/"freeze.json")
    assert all(digest(OUT/f)==h for f,h in receipt["artifacts"].items())
    assert receipt["panel"]==digest(transfer.BLIND) and receipt["profiles"]==digest(dst)
    gold=read(HERE/"labels.json")
    assert digest(HERE/"labels.json")==read(HERE/"cohort_manifest.json")["labels_sha256"]
    records=[]
    for row in gold:
        mid,truth=row["molecule_id"],row["truth_metric_key"]
        keys=tails.loc[tails.molecule_id.eq(mid),"metric_key"].tolist()
        records.append(dict(molecule_id=mid,name=row.get("name",mid),chemotype=row["category"],eligible=bool(wanted[mid]),
              complete=coverage[mid]["complete"],head_proposed=mid in heads,
              correct_head=mid in heads and transfer.direct_ice.canonical(heads[mid])==truth,
              tail_proposed=bool(keys),correct_tail=truth in keys))
    df=pd.DataFrame(records)
    df.to_csv(OUT/"pairs.csv",index=False)
    metrics={k:int(df[k].sum()) for k in ("eligible","complete","head_proposed","correct_head","tail_proposed","correct_tail")}
    metrics.update(identities=len(df),profiles=len(profiles),valid=sum(v is not None for v in profiles.values()),
                   truth_in_both_windows=read(HERE/"transfer/report.json")["truth_in_both_candidate_windows"],
                   distinct_correct_proposals=int((df.correct_head|df.correct_tail).sum()),paired_baseline_available=False)
    write(OUT/"report.json",metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    run()

"""Score R93 from sealed lists and optionally follow the existing private R80 run locally."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import pandas as pd

from public_scorer import EXP, HERE, RESULTS, WORK, read, save, sha
from score_locked import compare, pos, rr


def inputs():
    return {name:sha(HERE/name) for name in ("R93_CATALOGO.txt","catalog_entry.py","run.py","score_catalogue.py","score_locked.py")}


def profile(frame):
    return dict(n=len(frame),ranks={arm:dict(mrr=float(rr(frame[arm]).mean()),top1=int(frame[arm].eq(1).sum()),
                top25=int(frame[arm].gt(0).sum())) for arm in ("original","catalogue")},
                delta=compare(frame,"original","catalogue"))


def score(panel):
    file = WORK/f"{panel}_catalogue_blind.json"
    lock = read(RESULTS/f"{panel}_catalogue_lock.json")
    assert sha(file)==lock["decisions"] and sha(HERE/"R93_CATALOGO.txt")==lock["protocol"]
    assert sha(HERE/"catalog_entry.py")==lock["implementation"]
    rows = read(file)
    if panel=="reserve":
        prior = RESULTS/"reserve_same_por_consulta.csv"
        expected = read(RESULTS/"reserve_same_metrics.json")["per_query"]
    else:
        prior = RESULTS/f"{panel}_por_consulta.csv"
        expected = read(RESULTS/f"{panel}_metrics.json")["per_query"]
    assert sha(prior)==expected
    previous = pd.read_csv(prior).set_index("query")
    assert set(rows)==set(previous.index)
    records = []
    for q,r in sorted(rows.items()):
        t = previous.loc[q]
        a,b = r["original"],r["outcome"]
        old,new = pos(a,t.key),pos(b,t.key)
        assert old==t.original and (not old or not new or old==new)
        action = r["action"]
        if action:
            slot,key = action
            assert key not in a and b[slot]==key
            assert (a[:slot]+[key]+a[slot+1:])==b
        records.append(dict(query=q,key=t.key,scaffold=int(t.scaffold),source=t.source,original=old,catalogue=new,
                            original_catalogue_changed=a!=b,admitted=action[1] if action else None,
                            removed=a[action[0]] if action and action[0]<len(a) else None,
                            slot=action[0]+1 if action else None))
    frame = pd.DataFrame(records)
    dest = RESULTS/f"{panel}_catalogue_por_consulta.csv"
    frame.to_csv(dest,index=False,lineterminator="\n")
    result = dict(panel=panel,lock=sha(RESULTS/f"{panel}_catalogue_lock.json"),by_query=sha(dest),overall=profile(frame),
                  sources={s:profile(g) for s,g in frame.groupby("source")})
    save(RESULTS/f"{panel}_catalogue_metrics.json",result)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",result["overall"]["delta"])
    print(panel,result["overall"],flush=True)


def follow():
    plan = RESULTS/"r93_confirmacion_lock.json"
    assert read(plan)==inputs()
    dest = RESULTS/"r93_confirmacion.json"
    def state(phase, **details):
        save(dest,dict(phase=phase,queries=199,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**details))
    state("ESPERANDO_V589")
    while not (RESULTS/"reserve_same_metrics.json").is_file():
        if read(RESULTS/"r92_confirmacion.json")["phase"] in {"REQUIERE_REVISION","REQUIERE_SALIDA_V589"}:
            state("REQUIERE_SALIDA_V589")
            return
        time.sleep(45)
    try:
        from catalog_entry import run
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            run("reserve")
        score("reserve")
        state("EVALUADO",result=sha(RESULTS/"reserve_catalogue_metrics.json"))
    except Exception as err:
        state("REQUIERE_REVISION",detail=repr(err))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["r74","r78","dev","reserve","lock","follow"])
    stage=parser.parse_args().stage
    if stage=="follow":
        follow()
    elif stage=="lock":
        dest=RESULTS/"r93_confirmacion_lock.json"
        if dest.exists():
            assert read(dest)==inputs()
        else:
            assert not (EXP/"r89_consensus_guard/results/v589_results.json").exists()
            save(dest,inputs())
    else:
        score(stage)

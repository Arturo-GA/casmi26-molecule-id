"""Change only the admitted molecule in the already locked GPU decisions of R93."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import pandas as pd

from public_scorer import BANK, EXP, HERE, RESULTS, R86, WORK, read, save, sha
from score_locked import compare, pos, rr


def inputs():
    return {name:sha(HERE/name) for name in ("CONTROL_PRIOR.txt","catalogue_control.py","score_locked.py","R93_CATALOGO.txt","catalog_entry.py")}


def run(panel):
    source = WORK/f"{panel}_catalogue_blind.json"
    official = read(RESULTS/f"{panel}_catalogue_lock.json")
    assert sha(source)==official["decisions"] and official["protocol"]==sha(HERE/"R93_CATALOGO.txt")
    parent = read(source)
    if panel=="reserve":
        assert read(RESULTS/"prior_confirmacion_lock.json")==inputs()
        assert sha(BANK)==read(R86/"results/confirmation_lock.json")["bank"]
        catalogues = {q:[v[1] for v in r["pool"]] for q,r in read(BANK).items() if q in parent}
        pool_hash = sha(BANK)
    else:
        file = WORK/f"{panel}_blind.json"
        assert sha(file)==official["parent"]
        catalogues = {q:r["pool"] for q,r in read(file).items()}
        pool_hash = sha(file)
    actions = {}
    for q,r in parent.items():
        before = r["original"]
        seq = list(before)
        action = r["action"]
        if action is not None:
            j = action[0]
            added = next(k for k in catalogues[q][:25] if k not in before)
            seq[j:j+1] = [added]
            assert added not in before and seq[:j]==r["outcome"][:j] and seq[j+1:]==r["outcome"][j+1:]
        actions[q] = seq
    blind = WORK/f"{panel}_prior_blind.json"
    save(blind, actions)
    lock = dict(panel=panel,parent=sha(source),catalogue=pool_hash,actions=sha(blind),code=inputs())
    save(RESULTS/f"{panel}_prior_lock.json", lock)
    # Join the truth only after the complete set of actions is sealed.
    file = RESULTS/f"{panel}_catalogue_por_consulta.csv"
    assert sha(file)==read(RESULTS/f"{panel}_catalogue_metrics.json")["by_query"]
    labels = pd.read_csv(file).set_index("query")
    assert set(labels.index)==set(actions)
    rows = []
    for q,seq in actions.items():
        r,t = parent[q],labels.loc[q]
        added = seq[r["action"][0]] if r["action"] else None
        out = pos(seq,t.key)
        assert not (t.original and out and t.original!=out)
        assert bool(t.original and not out) == bool(t.original and not t.catalogue)
        rows.append(dict(query=q,key=t.key,source=t.source,scaffold=int(t.scaffold),original=t.original,
                         catalogue=t.catalogue,prior=out,original_prior_changed=seq!=r["original"],
                         catalogue_prior_changed=seq!=r["outcome"],admitted=added,removed=t.removed,slot=t.slot))
    frame = pd.DataFrame(rows)
    path = RESULTS/f"{panel}_prior_por_consulta.csv"
    frame.to_csv(path,index=False,lineterminator="\n")
    def metrics(g):
        return dict(n=len(g),top25=int(g.prior.gt(0).sum()),top1=int(g.prior.eq(1).sum()),mrr=float(rr(g.prior).mean()),
                    versus_original=compare(g,"original","prior"),versus_spectral=compare(g,"catalogue","prior"))
    result = dict(by_query=sha(path),lock=sha(RESULTS/f"{panel}_prior_lock.json"),overall=metrics(frame),
                  sources={s:metrics(g) for s,g in frame.groupby("source")})
    save(RESULTS/f"{panel}_prior_metrics.json",result)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",result["overall"]["versus_original"])
    print(panel, result["overall"],flush=True)


def follow():
    dest = RESULTS/"prior_confirmacion.json"
    def state(phase, **details):
        save(dest,dict(phase=phase,queries=199,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**details))
    assert inputs()==read(RESULTS/"prior_confirmacion_lock.json")
    state("ESPERANDO_V589")
    while not (RESULTS/"reserve_catalogue_metrics.json").exists():
        if read(RESULTS/"r93_confirmacion.json")["phase"] in {"REQUIERE_REVISION","REQUIERE_SALIDA_V589"}:
            state("REQUIERE_SALIDA_V589")
            return
        time.sleep(45)
    try:
        run("reserve")
        state("EVALUADO",result=sha(RESULTS/"reserve_prior_metrics.json"))
    except Exception as exc:
        state("REQUIERE_REVISION",detail=repr(exc))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["lock","follow","dev","r74","r78","reserve"])
    stage=parser.parse_args().stage
    if stage=="lock":
        dest = RESULTS/"prior_confirmacion_lock.json"
        if dest.exists():
            assert read(dest)==inputs()
        else:
            assert not (EXP/"r89_consensus_guard/results/v589_results.json").exists()
            save(dest,inputs())
    elif stage=="follow":
        follow()
    else:
        run(stage)

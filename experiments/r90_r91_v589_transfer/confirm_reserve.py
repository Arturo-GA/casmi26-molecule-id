"""Evaluate the fixed same-slot rule when the official V589 rankings and parent decisions arrive."""
import argparse
from datetime import datetime, timezone
import os
import sys
import time

from public_scorer import BANK, EXP, HERE, RESULTS, ROOT, R80, WORK, development, read, save, sha

R89 = EXP/"r89_consensus_guard"
STATE = RESULTS/"r92_confirmacion.json"


def inputs():
    return dict(protocol=sha(HERE/"R92_PUESTO.txt"), program=sha(HERE/"confirm_reserve.py"),
                evaluation=sha(HERE/"score_same.py"), measures=sha(HERE/"score_locked.py"),
                decisions=sha(HERE/"run.py"), previous=sha(R89/"results/transfer_lock.json"),
                parent_admissions=sha(EXP/"r85_selective_replacement/model_lock.json"),
                roster=sha(EXP/"r81_r82_parallel/catalog_by_query.csv"))


def state(phase, **details):
    save(STATE, dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**details))


def execute():
    sys.path.append(str(ROOT))
    from experiments.r90_r91_v589_transfer import run as trial
    from common import OLD_CACHE
    from confirmation import load_rankings
    from score_same import score
    from threadpoolctl import threadpool_limits

    assert read(RESULTS/"r92_confirmacion_lock.json") == inputs()
    original, ordered = load_rankings()
    ids = set(original)-development()
    assert len(ids)==199 and len(original)==500
    base = {q:original[q] for q in ids}
    nominations = read(OLD_CACHE/"r84_actions.json")["actions"]
    accepted = read(trial.CACHE85/"v589_actions.json")["by_query"]
    fixed = {}
    for q,seq in base.items():
        decision = accepted[q].get("full")
        challenger = nominations.get(q,{}).get("genuine")
        fixed[q] = trial.predict.apply_action(seq,challenger,(decision[1],decision[1]) if decision else None)
        assert set(fixed[q]) == set(ordered[q])
    assert sha(BANK)==trial.pins()["r86_bank"]
    bank = read(BANK)
    readouts = {}
    for arm in ("contrast","peaks"):
        file = trial.PREV_WORK/f"{arm}_reserve.json"
        assert sha(file)==trial.pins()["reserved_scores"][arm]
        readouts[arm] = read(file)
    pools, missing = {}, {}
    for q in ids:
        source = bank[q]["pool"]
        signals = [v[q] for v in readouts.values()]
        assert all(v is None or len(v)==len(source) for v in signals)
        pools[q] = [(s,k,r+[v[i] if v is not None else None for v in signals]) for i,(s,k,r) in enumerate(source)]
        inside = {s for s,k,r in pools[q]}
        missing[q] = [s for s in fixed[q] if s not in inside]
    all_scans = trial.queries(R80/"queries.parquet")
    scans = {q:all_scans[q] for q in ids}
    with threadpool_limits(limits=2):
        extra = trial.extra_readouts(scans, missing)
        rows = trial.decisions(base,fixed,pools,extra)
        adaptive = trial.decisions(base,{q:ordered[q] for q in ids},pools,extra)
    official_file = ROOT/".cache/r89_consensus/actual_actions.json"
    assert sha(official_file)==read(R89/"results/actual_lock.json")["actions"]
    official = read(official_file)
    for q,r in adaptive.items():
        assert r["original"]==official[q]["v589"] and r["r86"]==official[q]["base"]
        assert r["guard"]==trial.replace(r["r86"],official[q]["actions"]["guard"])
    blind = WORK/"reserve_same_blind.json"
    parent = WORK/"reserve_adaptive.json"
    save(blind,rows)
    save(parent,adaptive)
    save(RESULTS/"reserve_same_lock.json",dict(panel="reserve",n=len(rows),decisions=sha(blind),parent=sha(parent),
         official=sha(official_file),protocol=sha(HERE/"R92_PUESTO.txt"),frozen=inputs(),device=trial.torch.cuda.get_device_name()))
    score("reserve")


def follow():
    assert read(RESULTS/"r92_confirmacion_lock.json") == inputs()
    target = R89/"results/v589_results.json"
    state("ESPERANDO_V589",queries=199)
    while not target.is_file():
        remote = read(EXP/"r80_v589_polarity/state.json")["phase"]
        if remote in {"ERROR","CANCELLED","CANCELED","FOLLOWUP_ERROR"} or read(R89/"results/confirmation_state.json")["phase"]=="REQUIERE_REVISION":
            state("REQUIERE_SALIDA_V589",upstream=remote)
            return
        time.sleep(45)
    try:
        execute()
        state("EVALUADO",result=sha(RESULTS/"reserve_same_metrics.json"))
    except Exception as err:
        state("REQUIERE_REVISION",detail=repr(err))
        raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lock","follow"])
    stage = parser.parse_args().stage
    if stage=="lock":
        dest = RESULTS/"r92_confirmacion_lock.json"
        if dest.exists():
            assert read(dest) == inputs()
        else:
            assert not (R89/"results/v589_results.json").exists()
            save(dest, inputs())
    else:
        follow()

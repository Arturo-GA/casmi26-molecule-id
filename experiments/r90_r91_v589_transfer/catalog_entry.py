"""R93 admits one previously overlooked top-catalogue entry to the original list."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from public_scorer import BANK, EXP, HERE, RESULTS, ROOT, R80, WORK, development, read, save, sha

sys.path.append(str(ROOT))
from experiments.r90_r91_v589_transfer import run as trial
from archived import allowed_catalogue, archive_inputs
from confirmation import scale, load_rankings
from guard import protected_action
from threadpoolctl import threadpool_limits


def decide(pool, base, keys, extra, cutoff):
    top_catalogue = {k for s,k,r in pool[:25]}
    outside = [(k,r) for s,k,r in pool[:25] if k not in keys]
    valid = {s:r for s,k,r in pool}
    valid.update(extra)
    if not outside or not base or not all(keys) or any(s not in valid for s in base):
        return None
    matrix = np.asarray([r for s,k,r in pool],dtype=float)
    values = np.asarray([valid[s] for s in base]+[r for k,r in outside],dtype=float)
    signals = [scale(matrix[:,i],values[:,i]) if np.isfinite(matrix[:,i]).all() and np.isfinite(values[:,i]).all()
               else None for i in range(4)]
    inverse,two,contrast,peaks = signals
    if contrast is None:
        return None
    combined = contrast if two is None else .75*contrast+.25*two
    targets = [k for k,r in outside]
    replaceable = set(keys)-top_catalogue
    nomination = trial.transfer_action(keys, replaceable, targets, combined, cutoff)
    if nomination is None:
        return None
    n = len(base)
    target = nomination[1]
    views = [v[:n] for v in (combined,inverse,peaks,two) if v is not None]
    return protected_action(keys,replaceable,target,combined[n+targets.index(target)],combined[:n],views)


def reserve_inputs():
    original,_ = load_rankings()
    ids = set(original)-development()
    assert len(ids)==199 and len(original)==500
    base = {q:original[q] for q in ids}
    pinned = trial.pins()
    assert sha(BANK)==pinned["r86_bank"]
    bank = read(BANK)
    scores = []
    for arm in ("contrast","peaks"):
        path = trial.PREV_WORK/f"{arm}_reserve.json"
        assert sha(path)==pinned["reserved_scores"][arm]
        scores.append(read(path))
    pools, missing = {}, {}
    for q in ids:
        p = bank[q]["pool"]
        assert all(net[q] is None or len(net[q])==len(p) for net in scores)
        pools[q] = [(s,k,r+[None if net[q] is None else net[q][i] for net in scores]) for i,(s,k,r) in enumerate(p)]
        available = {s for s,k,r in pools[q]}
        missing[q] = [s for s in base[q] if s not in available]
    scans = trial.queries(R80/"queries.parquet")
    extra = trial.extra_readouts({q:scans[q] for q in ids},missing)
    return base,pools,extra,sha(R80/"remote_v1/r80_blind_rankings.csv")


def run(panel):
    trial.torch.set_num_threads(2)
    device = trial.torch.cuda.get_device_name()
    if panel=="reserve":
        base,pools,extra,parent = reserve_inputs()
    else:
        lock = read(RESULTS/f"{panel}_lock.json")
        prior = read(WORK/f"{panel}_blind.json")
        parent = sha(WORK/f"{panel}_blind.json")
        assert lock["decisions"]==parent
        if panel=="dev":
            _,base,pools,_,origins = trial.public_evidence()
            assert origins==lock["original_inputs"]
            extra = {q:{} for q in base}
        else:
            query,ranking,mask,base = archive_inputs(panel)
            scans = trial.queries(query)
            _,masses = trial.views(scans)
            candidates,denied = allowed_catalogue(masses,mask)
            assert denied==lock["rejected_catalog_rows"] and sha(ranking)==lock["original_inputs"]["baseline"]
            raw = trial.extra_readouts(scans,{q:list(dict.fromkeys([s for s,k in p]+base[q])) for q,p in candidates.items()})
            pools = {q:[(s,k,raw[q][s]) for s,k in p] for q,p in candidates.items()}
            extra = {q:{s:raw[q][s] for s in b if s in raw[q]} for q,b in base.items()}
        assert all([k for s,k,r in p]==prior[q]["pool"] for q,p in pools.items())
    cutoff = trial.thresholds()["contrast"]
    actions = {}
    for q, seq in base.items():
        keys = list(map(trial.identity,seq))
        if panel!="reserve":
            assert keys == prior[q]["original"]
        action = decide(pools[q], seq, keys, extra[q], cutoff)
        protected = [k for s,k,r in pools[q][:25]]
        result = trial.replace(keys,action)
        assert all(k in result for k in keys if k in protected)
        if action:
            assert action[1] not in keys and action[1] in protected
        actions[q] = dict(original=keys,outcome=result,action=action)
    file = WORK/f"{panel}_catalogue_blind.json"
    save(file,actions)
    rec = dict(panel=panel,n=len(actions),parent=parent,decisions=sha(file),protocol=sha(HERE/"R93_CATALOGO.txt"),
               implementation=sha(HERE/"catalog_entry.py"),device=device,threshold=cutoff)
    save(RESULTS/f"{panel}_catalogue_lock.json", rec)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",rec)
    print(panel, device, sum(r["action"] is not None for r in actions.values()), "cambios sellados", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("panel",choices=["r74","r78","dev","reserve"])
    with threadpool_limits(limits=2):
        run(parser.parse_args().panel)

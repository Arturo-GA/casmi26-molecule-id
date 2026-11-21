"""Use the existing R85 same-slot option, followed by the unchanged R86 and R89 rules."""
import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

from public_scorer import EXP, HERE, RESULTS, ROOT, WORK, read, save, sha

sys.path.append(str(ROOT))
from experiments.r90_r91_v589_transfer import run as trial
from archived import allowed_catalogue, archive_inputs
from threadpoolctl import threadpool_limits


def replay(panel):
    parent = read(RESULTS/f"{panel}_lock.json")
    blind = WORK/f"{panel}_blind.json"
    assert parent["decisions"] == sha(blind) and parent["program"]==sha(HERE/"run.py")
    prior = read(blind)
    if panel == "dev":
        scans,base,pools,_,origins = trial.public_evidence()
        assert origins == parent["original_inputs"]
        candidates = {q:[(s,k) for s,k,r in p] for q,p in pools.items()}
        extra = {q:{} for q in base}
    else:
        query, ranking, mask_dir,base = archive_inputs(panel)
        assert sha(query)==parent["original_inputs"]["queries"] and sha(ranking)==parent["original_inputs"]["baseline"]
        assert sha(mask_dir/"reference_mask.json")==parent["original_inputs"]["mask"]
        scans = trial.queries(query)
        _, masses = trial.views(scans)
        candidates,denied = allowed_catalogue(masses, mask_dir)
        assert denied==parent["rejected_catalog_rows"]
        raw = trial.extra_readouts(scans,{q:list(dict.fromkeys(base[q]+[s for s,k in p])) for q,p in candidates.items()})
        pools = {q:[(s,k,raw[q][s]) for s,k in p] for q,p in candidates.items()}
        extra = {q:{s:raw[q][s] for s in seq if s in raw[q]} for q,seq in base.items()}
    assert set(prior) == set(base)
    assert all(prior[q]["pool"] == [k for s,k,r in p] for q,p in pools.items())
    active = {q:v for q,v in base.items() if v}
    # The deployed R85 predictor uses this same transformation of its accepted action.
    original_apply = trial.predict.apply_action
    def same_position(seq, new, action):
        return original_apply(seq, new, (action[1],action[1]) if action is not None else None)
    with patch.object(trial.predict,"apply_action",same_position):
        after = trial.deployed_r85({q:scans[q] for q in active},active,candidates)
    after.update({q:[] for q in base if q not in active})
    rows = trial.decisions(base,after,pools,extra)
    for q,row in rows.items():
        assert row["original"]==prior[q]["original"]
        assert set(row["r85"])==set(prior[q]["r85"])
        assert all((a==b or b not in row["original"]) for a,b in zip(row["original"],row["r85"]))
    dest = WORK/f"{panel}_same_blind.json"
    save(dest,rows)
    rec = dict(panel=panel, parent=parent["decisions"], decisions=sha(dest),protocol=sha(HERE/"R92_PUESTO.txt"),
               program=sha(HERE/"same_slot.py"),original_program=parent["program"], device=trial.torch.cuda.get_device_name(),
               n=len(rows))
    save(RESULTS/f"{panel}_same_lock.json",rec)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",rec)
    print(panel, rec["device"], rec["n"], "sustituciones selladas", flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=["r74","r78","dev"])
    with threadpool_limits(limits=2):
        replay(parser.parse_args().panel)

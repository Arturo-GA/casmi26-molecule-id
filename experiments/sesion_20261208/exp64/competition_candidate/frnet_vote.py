"""Score the protected FRNet vote on original .531 lists."""

from functools import lru_cache
from time import time


def collect_votes(rows, previous, library, spectra, scope, cfg, docs, score, identity, policy, deadline, donors=None):
    if set(rows)!=set(previous):
        raise ValueError('The native and pre-neighbor inputs have different query inventories')
    key = lru_cache(maxsize=None)(identity)
    winners, protected, operations = {},0,0
    for mid,native in rows.items():
        if time()>=deadline:
            raise TimeoutError('FRNet reached the joint overlay deadline before writing a result')
        if policy['protection'](mid,native,previous,library,key):
            protected += 1
            continue
        sid = mid if donors is None else donors.get(mid)
        choice, calls = policy['decision'](scope,cfg,native,spectra.get(sid,[]),docs,score,key)
        operations += calls
        if choice:
            selected = next(s for s in policy['split'](native) if key(s)==choice)
            winners[mid] = selected
    return winners,dict(rows=len(rows),protected=protected,fragment_scored=operations,frnet_winners=len(winners))

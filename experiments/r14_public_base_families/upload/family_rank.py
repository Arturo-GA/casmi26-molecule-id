"""Label-free, conservative family fusion for an ordered public candidate list."""
import numpy as np

WEIGHT = 0.05
LIBRARY_GATE = 0.90

def fuse(candidates, scores, supported, weight=WEIGHT, protected=False):
    if not 0 <= weight <= 1:
        raise ValueError('weight must be in [0,1]')
    candidates = list(candidates)
    scores = np.asarray(scores, dtype=float)
    supported = np.asarray(supported, dtype=bool)
    assert scores.shape == supported.shape == (len(candidates),)
    if protected or weight == 0 or supported.sum() < 2:
        return candidates
    slots = np.flatnonzero(supported)
    values = scores[slots]
    assert np.isfinite(values).all()
    # Competition ranks preserve genuine auxiliary-score ties.
    family_rank = 1 + np.searchsorted(np.sort(-values), -values, side='left')
    combined = (1-weight)/(4+slots) + weight/(3+family_rank)
    order = np.argsort(-combined, kind='stable')
    result = candidates.copy()
    for slot, other in zip(slots, slots[order]):
        result[slot] = candidates[other]
    assert sorted(result) == sorted(candidates)
    assert all(result[i] == candidates[i] for i in np.flatnonzero(~supported))
    return result

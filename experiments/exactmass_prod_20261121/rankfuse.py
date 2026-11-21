"""Rank-fusion rules of the public base, re-implemented for local evaluation only (the Kaggle notebook runs its own
pinned modules). Checked against the pinned originals in check_contracts.py.

Public rule (leader-safe consensus): with b = baseline rank, n = neural rank among the same candidates, k = offset,
    rank 1   = argmax of 1/(k+b) + w_top/(k+n)
    ranks 2+ = the others ordered by 1/(k+b) + w_mid/(k+n)
"""
import numpy as np


def stable_rank(values):
    v = np.asarray(values, dtype=float)
    order = np.argsort(-v, kind='stable')
    r = np.empty(len(v), int)
    r[order] = np.arange(1, len(v) + 1)
    return r


def rrf_order(neural, weight, offset=3.0):
    n = len(neural)
    if weight == 0:
        return np.arange(n)
    base = np.arange(1, n + 1)
    return np.argsort(-(1.0 / (offset + base) + weight / (offset + stable_rank(neural))), kind='stable')


def leader_safe_order(neural, w_top=0.25, w_mid=0.75, offset=3.0):
    """New order as indices into the baseline order (0..n-1)."""
    s = np.asarray(neural, dtype=float)
    if len(s) == 0:
        return np.zeros(0, int)
    first = rrf_order(s, w_top, offset)
    if w_mid == w_top:
        return first
    lead = int(first[0])
    return np.asarray([lead] + [int(i) for i in rrf_order(s, w_mid, offset) if int(i) != lead], int)


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / max(x.std(), 1e-6)


def rr_at25(order, truth_index):
    """Reciprocal rank (0 beyond 25 or when the truth is absent) of baseline index `truth_index` after `order`."""
    if truth_index is None:
        return 0.0
    pos = int(np.flatnonzero(np.asarray(order) == truth_index)[0]) + 1
    return 1.0 / pos if pos <= 25 else 0.0


def paired_ci(delta, n_boot=4000, seed=0):
    d = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

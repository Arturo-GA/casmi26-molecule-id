"""Fingerprint-logit signals (wave 1, CPU) for sigbench_20261202.

Uses the FPNet logits saved by the bench (z_single, z_merged per query; fold-safe models) and the
candidate fingerprints recomputed locally with the public engine code (chem.raw_fingerprint + fp_bits).

Ideas covered (ids from IDEAS_100.md):
  B03 decoy-query hubness z-score (passatutto / CSI:FingerID decoys)  -> fp_hubz, fp_hubz_dot
  C02 out-of-domain penalty (landmark recognition)                    -> fp_hubmu (candidate prior score)
  A17 IOKR-like learned FP scorer, fold cross-fitted                  -> fp_learn
  D13 Jensen-Shannon view disagreement (single vs merged views)       -> fp_viewdis
All signals are computed for the base top-K candidates of each query (others NaN).
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

V3CODE = os.environ.get('V3CODE', '')
if V3CODE and V3CODE not in sys.path:
    sys.path.insert(0, V3CODE)

_BITS = None


def _init(bits_path):
    global _BITS
    _BITS = np.load(bits_path)
    if V3CODE and V3CODE not in sys.path:
        sys.path.insert(0, V3CODE)


def _fp_one(smi):
    from casmi import chem
    fp = chem.raw_fingerprint(smi)
    if fp is None:
        return None
    return np.packbits(fp[_BITS])


def fingerprints(smiles, bits_path, cache_dir, workers=6):
    """Packed selected-bit fingerprints for a list of SMILES (cached on disk)."""
    smiles = list(smiles)
    h = hashlib.sha1('\n'.join(smiles).encode()).hexdigest()[:16]
    f = os.path.join(cache_dir, f'fp_{h}.npz')
    if os.path.exists(f):
        d = np.load(f, allow_pickle=False)
        return d['fp'], d['ok']
    t = time.time()
    nb = len(np.load(bits_path))
    with Pool(workers, initializer=_init, initargs=(bits_path,)) as pool:
        res = pool.map(_fp_one, smiles, chunksize=256)
    ok = np.array([r is not None for r in res])
    nbytes = (nb + 7) // 8
    fp = np.stack([r if r is not None else np.zeros(nbytes, np.uint8) for r in res])
    np.savez_compressed(f, fp=fp, ok=ok)
    print(f'  fingerprints: {len(smiles)} in {time.time() - t:.0f}s, failed {int((~ok).sum())}', flush=True)
    return fp, ok


def unpack(fp_packed, nbits):
    return np.unpackbits(fp_packed, axis=1)[:, :nbits]


def _ll_matrix(F, Zlog_p, Zlog_q):
    """Bernoulli log-likelihood of each fingerprint row of F under each query (columns)."""
    return F @ Zlog_p.T + (1.0 - F) @ Zlog_q.T


def compute(q: pd.DataFrame, c: pd.DataFrame, top_mask: np.ndarray, zfile: str, bits_path: str,
            cache_dir: str, n_ref: int = 600, seed: int = 0, workers: int = 6) -> pd.DataFrame:
    d = np.load(zfile)
    zq = d['qid']; zs = d['z_single'].astype(np.float32); zm = d['z_merged'].astype(np.float32)
    zrow = {int(k): i for i, k in enumerate(zq)}
    za = 0.5 * (zs + zm)
    nbits = za.shape[1]
    lp = -np.logaddexp(0, -np.clip(za, -30, 30)); lq = -np.logaddexp(0, np.clip(za, -30, 30))
    sub = c.loc[top_mask, ['qid', 'smiles']]
    uniq = pd.unique(sub.smiles.values)
    fpk, ok = fingerprints(uniq, bits_path, cache_dir, workers)
    sidx = {s: i for i, s in enumerate(uniq)}
    # reference queries: random sample over the whole bench (different query and identity group)
    rng = np.random.default_rng(seed)
    ref = rng.choice(len(zq), size=min(n_ref, len(zq)), replace=False)
    grp_of = q.set_index('qid').grp.to_dict()
    ref_grp = np.array([grp_of.get(int(zq[r]), -1) for r in ref])
    out = pd.DataFrame(index=c.index, columns=['fp_hubz', 'fp_hubz_dot', 'fp_hubmu', 'fp_viewdis', 'fp_ll2'],
                       dtype='float64')
    t = time.time()
    for k, (qid, g) in enumerate(sub.groupby('qid', sort=False)):
        r = zrow.get(int(qid))
        if r is None:
            continue
        ii = np.array([sidx[s] for s in g.smiles.values])
        F = unpack(fpk[ii], nbits).astype(np.float32)
        keep = ref_grp != grp_of.get(int(qid), -2)
        R = ref[keep]
        llq = F @ lp[r] + (1 - F) @ lq[r]
        llr = F @ lp[R].T + (1 - F) @ lq[R].T                 # (n, nref)
        mu = llr.mean(1); sd = llr.std(1) + 1e-6
        dq = F @ za[r]; dr = F @ za[R].T
        dmu = dr.mean(1); dsd = dr.std(1) + 1e-6
        ps = 1 / (1 + np.exp(-np.clip(zs[r], -30, 30))); pm = 1 / (1 + np.exp(-np.clip(zm[r], -30, 30)))
        lls = F @ np.log(np.clip(ps, 1e-6, 1)) + (1 - F) @ np.log(np.clip(1 - ps, 1e-6, 1))
        llm = F @ np.log(np.clip(pm, 1e-6, 1)) + (1 - F) @ np.log(np.clip(1 - pm, 1e-6, 1))
        out.loc[g.index, 'fp_hubz'] = (llq - mu) / sd
        out.loc[g.index, 'fp_hubz_dot'] = (dq - dmu) / dsd
        out.loc[g.index, 'fp_hubmu'] = -mu / nbits * 100
        out.loc[g.index, 'fp_viewdis'] = -np.abs(lls - llm) / nbits * 100
        out.loc[g.index, 'fp_ll2'] = llq / nbits * 100
        if (k + 1) % 500 == 0:
            print(f'  fp signals {k + 1} queries {time.time() - t:.0f}s', flush=True)
    return out


def learned_scorer(q: pd.DataFrame, c: pd.DataFrame, top_mask: np.ndarray, zfile: str, bits_path: str,
                   cache_dir: str, base: np.ndarray, n_neg: int = 6, epochs: int = 4, lr: float = 0.02,
                   l2: float = 1e-5, seed: int = 0, workers: int = 6) -> pd.Series:
    """A17: per-bit weights learned with a pairwise logistic loss on (f_truth - f_decoy) * sigma(z) and
    (f_truth - f_decoy) * (1 - sigma(z)) features, cross-fitted over identity folds (P uses all F folds).
    Training pairs come from S2 F queries only (S1 repeats the same structures). Minibatch Adam in numpy."""
    d = np.load(zfile)
    zq = d['qid']; za = 0.5 * (d['z_single'].astype(np.float32) + d['z_merged'].astype(np.float32))
    zrow = {int(k): i for i, k in enumerate(zq)}
    nbits = za.shape[1]
    pz = (1 / (1 + np.exp(-np.clip(za, -30, 30)))).astype(np.float32)
    sub = c.loc[top_mask, ['qid', 'smiles', 'is_truth']].copy()
    sub['base'] = base[top_mask]
    uniq = pd.unique(sub.smiles.values)
    fpk, ok = fingerprints(uniq, bits_path, cache_dir, workers)
    sidx = {s: i for i, s in enumerate(uniq)}
    qinfo = q.set_index('qid')
    fold_of = qinfo.grp_fold.to_dict(); panel_of = qinfo.panel.to_dict(); scen_of = qinfo.scenario.to_dict()
    rng = np.random.default_rng(seed)
    pairs = {k: [] for k in range(5)}            # (query row, truth fp idx, decoy fp idx)
    for qid, g in sub.groupby('qid', sort=False):
        if panel_of[qid] == 'P' or scen_of[qid] != 'S2' or not g.is_truth.any() or zrow.get(int(qid)) is None:
            continue
        t = sidx[g[g.is_truth].smiles.iloc[0]]
        dec = g[~g.is_truth].sort_values('base', ascending=False).smiles.values[:n_neg]
        for s in dec:
            pairs[fold_of[qid]].append((zrow[int(qid)], t, sidx[s]))

    def fit(rows):
        rows = np.array(rows, np.int64)
        w = np.zeros(2 * nbits, np.float32); m = np.zeros_like(w); v = np.zeros_like(w)
        step = 0
        for ep in range(epochs):
            rng.shuffle(rows)
            for b in range(0, len(rows), 256):
                rr = rows[b:b + 256]
                ft = unpack(fpk[rr[:, 1]], nbits).astype(np.float32)
                fd = unpack(fpk[rr[:, 2]], nbits).astype(np.float32)
                p = pz[rr[:, 0]]
                diff = ft - fd
                X = np.concatenate([diff * p, diff * (1 - p)], 1)
                mrg = X @ w
                gcoef = -1.0 / (1.0 + np.exp(np.clip(mrg, -30, 30)))      # d/dm log(1+exp(-m))
                grad = (X * gcoef[:, None]).mean(0) + l2 * w
                step += 1
                m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad * grad
                w -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        return w

    models = {}
    for k in list(range(5)) + ['all']:
        tr = [x for kk in range(5) if kk != k for x in pairs[kk]] if k != 'all' else [x for kk in range(5) for x in pairs[kk]]
        if not tr:
            continue
        t0 = time.time()
        models[k] = fit(tr)
        print(f'  learned scorer fold {k}: {len(tr)} pairs, {time.time() - t0:.0f}s', flush=True)
    out = pd.Series(np.nan, index=c.index, dtype='float64')
    for qid, g in sub.groupby('qid', sort=False):
        r = zrow.get(int(qid))
        if r is None:
            continue
        key = 'all' if panel_of[qid] == 'P' else fold_of[qid]
        w = models.get(key)
        if w is None:
            continue
        F = unpack(fpk[[sidx[s] for s in g.smiles.values]], nbits).astype(np.float32)
        X = np.concatenate([F * pz[r][None, :], F * (1 - pz[r])[None, :]], 1)
        out.loc[g.index] = X @ w
    return out

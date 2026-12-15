"""Transductive (co-test) signals for sigbench_20261202: evidence from the other unlabelled queries.

Queries are linked by the modified cosine of their merged spectra (same polarity, precursor shift allowed).
For each candidate c of query i, neighbour queries j vote with their current candidate beliefs p_jk.
  N1C  replica of the public 0.520 network consensus: modcos >= 0.6 with >= 6 matched peaks,
       s = sum_j w_ij sum_{k<=10} p_jk T(c, c_jk) / sum_j w_ij                 (baseline, already public)
  A01  NAP consensus, any weight w_ij = modcos^2, top-10 neighbours                 (E21 is the same family)
  A02  ZODIAC-style mean-field: p_i <- softmax(base_i + beta * s_i(p)), 10 sweeps     (D20 label propagation)
  C06  pseudo-labels into the gallery: s = max_j sim_ij^4 * conf_j * T(c, top1_j)
  A06  class/scaffold vote: generic Murcko scaffold shared with neighbours' beliefs
  B16  cluster consensus: connected components at modcos >= 0.7, members vote equally
All use only spectra and base scores of the other queries (no labels).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

TOL = 0.01


@njit(cache=True)
def modcos(mz1, w1, mz2, w2, shift, tol):
    n1 = len(mz1); n2 = len(mz2)
    cap = n1 * n2
    sc = np.empty(cap); ia = np.empty(cap, np.int64); ib = np.empty(cap, np.int64)
    k = 0
    for i in range(n1):
        for j in range(n2):
            d = mz1[i] - mz2[j]
            if abs(d) <= tol or abs(d - shift) <= tol:
                sc[k] = w1[i] * w2[j]; ia[k] = i; ib[k] = j; k += 1
    if k == 0:
        return 0.0, 0
    o = np.argsort(-sc[:k])
    u1 = np.zeros(n1, np.bool_); u2 = np.zeros(n2, np.bool_)
    tot = 0.0; nm = 0
    for t in range(k):
        a = ia[o[t]]; b = ib[o[t]]
        if u1[a] or u2[b]:
            continue
        u1[a] = True; u2[b] = True
        tot += sc[o[t]]; nm += 1
    return tot, nm


def merged_spectrum(sub, mode, topk=60):
    """Merge a query's spectra of one polarity (max-normalised intensities, 0.01-Da bins), top-k peaks."""
    mzs, its, precs = [], [], []
    for mz, it, prec, md in zip(sub.mz, sub.it, sub.prec, sub['mode']):
        if md != mode or len(mz) == 0:
            continue
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        keep = mz < prec - 0.5
        mz, it = mz[keep], it[keep]
        if len(mz) == 0:
            continue
        mzs.append(mz); its.append(it / it.max()); precs.append(prec)
    if not mzs:
        return None
    mz = np.concatenate(mzs); it = np.concatenate(its)
    b = np.round(mz / TOL).astype(np.int64)
    df = pd.DataFrame({'b': b, 'mz': mz, 'it': it}).groupby('b').agg(mz=('mz', 'mean'), it=('it', 'sum'))
    df = df.sort_values('it', ascending=False).head(topk).sort_values('mz')
    w = np.sqrt(df.it.values); w = w / np.linalg.norm(w)
    return df.mz.values, w, float(np.median(precs))


def query_graph(spectra: pd.DataFrame, qids, min_match=6):
    """Dense similarity matrix (max over polarities) and matched-peak counts between queries in qids."""
    qids = list(qids)
    idx = {q: i for i, q in enumerate(qids)}
    by = {k: v for k, v in spectra[spectra.qid.isin(qids)].groupby('qid')}
    ms = {}
    for q in qids:
        for mode in (1, -1):
            r = merged_spectrum(by[q], mode) if q in by else None
            if r is not None:
                ms[(q, mode)] = r
    n = len(qids)
    S = np.zeros((n, n)); M = np.zeros((n, n), np.int64)
    for mode in (1, -1):
        keys = [q for q in qids if (q, mode) in ms]
        for a in range(len(keys)):
            mza, wa, pa = ms[(keys[a], mode)]
            for b in range(a + 1, len(keys)):
                mzb, wb, pb = ms[(keys[b], mode)]
                s, m = modcos(mza, wa, mzb, wb, pa - pb, TOL)
                i, j = idx[keys[a]], idx[keys[b]]
                if s > S[i, j]:
                    S[i, j] = S[j, i] = s; M[i, j] = M[j, i] = m
    return S, M


def _beliefs(c, score_col, topn=10, temp=1.0):
    """Per query: top-n candidate rows and softmax beliefs of the (z-scored) base score."""
    out = {}
    for qid, g in c.groupby('qid', sort=False):
        g = g.sort_values(score_col, ascending=False).head(topn)
        z = g[score_col].values
        z = (z - z.max()) / max(z.std(), 1e-6) / temp
        p = np.exp(z); p /= p.sum()
        out[qid] = (g.index.values, p)
    return out


def compute(q: pd.DataFrame, c: pd.DataFrame, spectra: pd.DataFrame, base: np.ndarray, fp: np.ndarray,
            scaffolds: np.ndarray | None = None, beta: float = 1.0, sweeps: int = 10) -> pd.DataFrame:
    """c: candidates of the co-test queries (index 0..n-1), fp: (n, bits) float32 fingerprints aligned with c."""
    c = c.copy(); c['base'] = base
    qids = list(pd.unique(c.qid))
    qi = {qq: i for i, qq in enumerate(qids)}
    S, M = query_graph(spectra, qids)
    W_n1c = np.where((S >= 0.6) & (M >= 6), S, 0.0)
    W_a01 = np.where(M >= 3, S ** 2, 0.0)
    # keep the 10 strongest neighbours per query for A01
    for i in range(len(qids)):
        row = W_a01[i]
        if (row > 0).sum() > 10:
            thr = np.sort(row)[-10]
            row[row < thr] = 0.0
    W_b16 = np.zeros_like(S)
    adj = (S >= 0.7) & (M >= 6)
    comp = -np.ones(len(qids), np.int64); cid = 0
    for i in range(len(qids)):
        if comp[i] >= 0:
            continue
        stack = [i]; comp[i] = cid
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]):
                if comp[v] < 0:
                    comp[v] = cid; stack.append(v)
        cid += 1
    for i in range(len(qids)):
        same = np.flatnonzero((comp == comp[i]))
        W_b16[i, same] = 1.0
        W_b16[i, i] = 0.0
    rows_by_q = {qq: g.index.values for qq, g in c.groupby('qid', sort=False)}
    nrm = np.linalg.norm(fp, axis=1) + 1e-9
    bits = fp.sum(1)

    def tan(a_rows, b_rows):
        A = fp[a_rows]; Bm = fp[b_rows]
        inter = A @ Bm.T
        return inter / np.maximum(bits[a_rows][:, None] + bits[b_rows][None, :] - inter, 1e-9)

    def consensus(W, beliefs, mode='tan'):
        s = np.zeros(len(c))
        for qq in qids:
            i = qi[qq]
            nb = np.flatnonzero(W[i] > 0)
            if len(nb) == 0:
                continue
            rows = rows_by_q[qq]
            acc = np.zeros(len(rows)); wsum = 0.0
            for j in nb:
                br, bp = beliefs[qids[j]]
                if mode == 'tan':
                    T = tan(rows, br)
                    acc += W[i, j] * (T @ bp)
                elif mode == 'scaf' and scaffolds is not None:
                    sc_i = scaffolds[rows]; sc_j = scaffolds[br]
                    acc += W[i, j] * np.array([(bp * (sc_j == s_)).sum() if s_ else 0.0 for s_ in sc_i])
                wsum += W[i, j]
            s[rows] = acc / max(wsum, 1e-9)
        return s

    bel0 = _beliefs(c, 'base')
    out = pd.DataFrame(index=c.index)
    out['tr_n1c'] = consensus(W_n1c, bel0)
    out['tr_a01'] = consensus(W_a01, bel0)
    out['tr_b16'] = consensus(W_b16, bel0)
    if scaffolds is not None:
        out['tr_a06'] = consensus(W_a01, bel0, mode='scaf')
    # C06: pseudo-label analog: max over neighbours of sim^4 * conf * T(c, top1_j)
    s = np.zeros(len(c))
    for qq in qids:
        i = qi[qq]
        nb = np.flatnonzero(S[i] > 0.3)
        if len(nb) == 0:
            continue
        rows = rows_by_q[qq]
        best = np.zeros(len(rows))
        for j in nb:
            br, bp = bel0[qids[j]]
            T = tan(rows, br[:1])[:, 0]
            best = np.maximum(best, (S[i, j] ** 4) * bp[0] * T)
        s[rows] = best
    out['tr_c06'] = s
    # C22 test-set frequency ("magic" graph feature, Quora): number of OTHER co-test queries whose base top-3 holds
    # a close relative (Tanimoto >= 0.7) of the candidate, independent of spectral similarity; the blend picks the
    # sign (positive = family support, negative = exclusivity in the spirit of UNIQ).
    top3 = {qq: bel0[qq][0][:3] for qq in qids}
    allt = np.concatenate([top3[qq] for qq in qids])
    owner = np.concatenate([[qi[qq]] * len(top3[qq]) for qq in qids])
    s = np.zeros(len(c))
    for qq in qids:
        rows = rows_by_q[qq]
        T = tan(rows, allt)
        other = owner != qi[qq]
        hit = (T[:, other] >= 0.7)
        if hit.size:
            s[rows] = np.array([len(set(owner[other][h])) for h in hit])
    out['tr_c22'] = s
    # A02 mean-field: iterate beliefs with the consensus term (A01 weights)
    zb = c.groupby('qid').base.transform(lambda x: (x - x.mean()) / max(x.std(ddof=0), 1e-6)).values  # ddof=0: single-candidate lists stay finite
    cur = c[['qid']].copy(); cur['sc'] = zb
    for _ in range(sweeps):
        bel = _beliefs(cur.assign(base=cur.sc), 'base')
        cons = consensus(W_a01, bel)
        cz = np.nan_to_num(pd.Series(cons).groupby(c.qid.values).transform(lambda x: (x - x.mean()) / max(x.std(ddof=0), 1e-6)).values)
        cur['sc'] = zb + beta * cz
    out['tr_a02'] = cur.sc.values - zb
    info = dict(n_queries=len(qids), n1c_edges=int((W_n1c > 0).sum() // 2), n1c_connected=int(((W_n1c > 0).sum(1) > 0).sum()),
                a01_connected=int(((W_a01 > 0).sum(1) > 0).sum()), clusters=int(cid),
                b16_clustered=int(((W_b16 > 0).sum(1) > 0).sum()))
    return out, info

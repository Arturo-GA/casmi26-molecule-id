"""Fragment-evidence signals (wave 1, CPU) for sigbench_20261202.

Ideas covered (source ids from IDEAS_100.md):
  B05 binomial peak significance (MS Amanda)        -> fr_bin
  B04 XCorr offset background correction (SEQUEST)  -> fr_xcorr
  A16 exclusive coverage within the shortlist       -> fr_excl
  B15 fragment rarity (MaRaCluster), shortlist IDF  -> fr_idfw ; corpus IDF -> fr_idfc
  A15 molDiscovery missing-fragment likelihood      -> fr_prec1 (precision of 1-cut fragments), fr_llr
  B14 candidate-unit ladders (Spectralis)           -> fr_ladder
All signals are computed for the base top-K candidates of each query (others NaN).
The fragmenter is the public MetFrag-lite of the v4g engine (casmi.frag), unchanged.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import binom

V3CODE = os.environ.get('V3CODE', '')
if V3CODE and V3CODE not in sys.path:
    sys.path.insert(0, V3CODE)
from casmi import chem, frag as fragmod  # noqa: E402

H = chem.MASS['H']
TOL_DA, TOL_PPM = 0.01, 15.0
OFFSETS = np.array([d for d in range(-40, 41) if abs(d) >= 3], np.float64)
UNIT_MIN, UNIT_MAX = 14.0, 330.0


@njit(cache=True)
def _explained(frag, mz, deltas, hshift, tol_da, tol_ppm, shift):
    n = len(mz); m = len(frag)
    ok = np.zeros(n, np.bool_)
    if m == 0:
        return ok
    for i in range(n):
        p = mz[i] - shift
        t = max(tol_da, mz[i] * tol_ppm * 1e-6)
        for d in deltas:
            if ok[i]:
                break
            for s in range(-hshift, hshift + 1):
                target = p - d - s * 1.00782503207
                j = np.searchsorted(frag, target)
                if j < m and abs(frag[j] - target) <= t:
                    ok[i] = True; break
                if j > 0 and abs(frag[j - 1] - target) <= t:
                    ok[i] = True; break
    return ok


@njit(cache=True)
def _frag_hits(frag, mz, deltas, hshift, tol_da, tol_ppm):
    """For each fragment: observed (any peak within tolerance for any delta / H shift)."""
    m = len(frag); n = len(mz)
    hit = np.zeros(m, np.bool_)
    if n == 0:
        return hit
    for k in range(m):
        for d in deltas:
            if hit[k]:
                break
            for s in range(-hshift, hshift + 1):
                ion = frag[k] + d + s * 1.00782503207
                t = max(tol_da, ion * tol_ppm * 1e-6)
                j = np.searchsorted(mz, ion)
                if j < n and abs(mz[j] - ion) <= t:
                    hit[k] = True; break
                if j > 0 and abs(mz[j - 1] - ion) <= t:
                    hit[k] = True; break
    return hit


@njit(cache=True)
def _ladder(mz, w, units, tol):
    """Intensity-weighted fraction of peak pairs whose difference matches a unit mass."""
    n = len(mz); tot = 0.0; hit = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(mz[j] - mz[i])
            if d < 13.5:
                continue
            ww = math.sqrt(w[i] * w[j])
            tot += ww
            k = np.searchsorted(units, d)
            if (k < len(units) and abs(units[k] - d) <= tol) or (k > 0 and abs(units[k - 1] - d) <= tol):
                hit += ww
    return hit / tot if tot > 0 else 0.0


_FRAG_CACHE: Dict[str, tuple] = {}


def frags_of(smiles: str):
    """(all fragments depth<=2, 1-cut fragments, unit masses) cached by SMILES."""
    r = _FRAG_CACHE.get(smiles)
    if r is not None:
        return r
    g = fragmod.mol_graph(smiles)
    if g is None:
        r = (np.zeros(0), np.zeros(0), np.zeros(0))
    else:
        w, bonds = g
        if len(bonds) == 0:
            f2 = np.array([w.sum()]); f1 = f2.copy()
        else:
            f2 = fragmod.fragment_masses(w, bonds, 2, 200000)
            f1 = fragmod.fragment_masses(w, bonds, 1, 20000)
        tot = float(w.sum())
        units = np.unique(np.round(np.concatenate([f1[(f1 >= UNIT_MIN) & (f1 <= UNIT_MAX)],
                                                   (tot - f1)[((tot - f1) >= UNIT_MIN) & ((tot - f1) <= UNIT_MAX)]]), 3))
        r = (f2, f1, np.sort(units))
    _FRAG_CACHE[smiles] = r
    return r


def prep_peaks(mz, it, prec, topk=64):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    keep = (mz > 30) & (mz < prec - 0.5)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return mz, it
    if len(mz) > topk:
        sel = np.argsort(-it)[:topk]; mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return mz[o], it[o] / it.max()


def build_corpus_idf(spectra: pd.DataFrame, bin_w=0.01):
    """Peak occurrence frequency per 0.01-Da bin over all bench spectra (document frequency by qid)."""
    from collections import Counter
    cnt = Counter(); nq = spectra.qid.nunique()
    for qid, sub in spectra.groupby('qid'):
        bins = set()
        for mz, it, prec in zip(sub.mz, sub.it, sub.prec):
            m, _ = prep_peaks(mz, it, prec)
            bins.update(np.round(m / bin_w).astype(np.int64).tolist())
        cnt.update(bins)
    return cnt, nq


def compute(q: pd.DataFrame, c: pd.DataFrame, spectra: pd.DataFrame, top_mask: np.ndarray,
            corpus=None, verbose=True) -> pd.DataFrame:
    out = pd.DataFrame(index=c.index, columns=['fr_bin', 'fr_xcorr', 'fr_excl', 'fr_idfw', 'fr_idfc', 'fr_prec1',
                                               'fr_llr', 'fr_ladder'], dtype='float64')
    spec_by_q = {k: v for k, v in spectra.groupby('qid')}
    cnt, nq = corpus if corpus is not None else (None, None)
    cidx = c.index[top_mask]
    cq = c.loc[cidx, ['qid', 'smiles']]
    done = 0
    for qid, sub in cq.groupby('qid', sort=False):
        sp = spec_by_q.get(qid)
        if sp is None:
            continue
        peaks = []
        for mz, it, prec, ad in zip(sp.mz, sp.it, sp.prec, sp.adduct):
            m, w = prep_peaks(mz, it, prec)
            if len(m) >= 2:
                peaks.append((m, np.sqrt(w), np.array(fragmod.ion_deltas(ad), np.float64), prec))
        if not peaks:
            continue
        rows = sub.index.values
        F = [frags_of(s) for s in sub.smiles.values]
        nC = len(rows)
        # explained masks per candidate per spectrum
        ok_all = [[_explained(F[i][0], m, d, 2, TOL_DA, TOL_PPM, 0.0) for (m, w, d, prec) in peaks] for i in range(nC)]
        res = np.full((nC, 8), np.nan)
        # shortlist rarity: number of candidates explaining each peak
        hcount = [np.sum([ok_all[i][si] for i in range(nC)], axis=0) for si in range(len(peaks))]
        hmed = [np.median(np.stack([ok_all[i][si] for i in range(nC)]).astype(np.float64), axis=0) for si in range(len(peaks))]
        for i in range(nC):
            f2, f1, units = F[i]
            vb, vx, ve, vw, vc, vp, vl, vd = [], [], [], [], [], [], [], []
            for si, (m, w, d, prec) in enumerate(peaks):
                ok = ok_all[i][si]; tot = w.sum()
                N = len(m); n = int(ok.sum())
                # B05 binomial: chance probability a random peak hits a fragment ion window
                span = max(prec - 30.0, 50.0)
                f_in = f2[(f2 > 10) & (f2 < prec)]
                p = min(0.95, max(1e-4, len(f_in) * len(d) * 5 * 2 * TOL_DA / span))
                vb.append(float(-np.log10(max(binom.sf(n - 1, N, p), 1e-300))) if n > 0 else 0.0)
                e0 = w[ok].sum() / tot
                eb = np.mean([w[_explained(f2, m, d, 2, TOL_DA, TOL_PPM, off)].sum() / tot for off in OFFSETS[::4]])
                vx.append(e0 - eb)
                ve.append(float((w * np.clip(ok.astype(np.float64) - hmed[si], 0, None)).sum() / tot))
                hc = np.maximum(hcount[si], 1)
                vw.append(float((w * ok / hc).sum() / (w / hc).sum()))
                if cnt is not None:
                    bins = np.round(m / 0.01).astype(np.int64)
                    idf = np.array([math.log((nq + 1) / (cnt.get(int(b), 0) + 1)) for b in bins])
                    vc.append(float((w * idf * ok).sum() / max((w * idf).sum(), 1e-9)))
                f1r = f1[(f1 > 50) & (f1 < prec - 17)]
                if len(f1r):
                    hit = _frag_hits(f1r, m, d, 1, TOL_DA, TOL_PPM)
                    prec1 = hit.mean()
                    p0 = min(0.5, N * 2 * TOL_DA * 3 / span)
                    pt = 0.35
                    llr = float(hit.sum() * math.log(pt / p0) + (len(hit) - hit.sum()) * math.log((1 - pt) / (1 - p0)))
                    vp.append(prec1); vl.append(llr / max(len(hit), 1))
                vd.append(_ladder(m, w * w, units, 0.005) if len(units) else 0.0)
            res[i] = [max(vb), max(vx), max(ve), max(vw), max(vc) if vc else np.nan,
                      max(vp) if vp else np.nan, max(vl) if vl else np.nan, max(vd)]
        out.loc[rows] = res
        done += 1
        if verbose and done % 200 == 0:
            print(f'  frag signals: {done} queries', flush=True)
    return out

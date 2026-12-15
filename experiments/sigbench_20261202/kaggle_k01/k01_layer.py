"""K01 neighbour spectral-transfer rank layer, deployable variant (sigbench_20261202, 3-dic-2026).

Self-contained module for a final cell of the public 0.520 pipeline (it reads the library that pipeline already
writes to work/: spec_{off,mz,it}.npy, spec_meta.parquet, train_structs.parquet). Nothing here was submitted.

Per molecule (final list of up to 25 SMILES in rank order + its query spectra):
  1. neighbours: top 10 library structures by Morgan r2 2048-bit Tanimoto (>= 0.2) within +-200 Da of the query
     mass M, excluding the candidate itself (same InChIKey14 key) and every library structure with the query's mass
     (|m - M| < 0.01 Da). The second rule is what makes it deployable: the unknown answer of a class-1 query can never
     serve as a neighbour of a decoy (bench variant "xiso").
  2. s = hybrid mass-shifted entropy similarity (tol 0.01 Da / 20 ppm; shift = M - m_neighbour; same kernel as the
     public engine's analog search) between the merged query spectrum of a polarity and up to 3 library spectra per
     (neighbour, polarity) ([M+H]+ / [M-H]- first, most clean peaks); s = max.
  3. kn = sum(tan^4 * s) / sum(tan^4)  (NaN when no neighbour).
Rank layer: score_i = -ln(rank_i) + lam * z(kn)_i inside the list (z over candidates with a value, missing -> 0);
the first `keep` ranks are fixed. lam and keep come from the bench rank-only simulation (results/rankblend).
Any failure on a molecule keeps its original list.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
except Exception:  # pragma: no cover - pure-python fallback (slow but correct)
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

NBITS, NW = 2048, 32
WIN, TOPN, TAN_MIN, PER_STRUCT, ISO_DA = 200.0, 10, 0.2, 3, 0.01
TOL, PPM, FLOOR, TOPK, POWER, ENTW = 0.01, 20.0, 0.002, 256, 1.0, True
LOG4 = math.log(4.0)
ADDUCT_SHIFT = {  # neutral mass = (prec - shift) / nmol
    '[M+H]+': (1.007276, 1), '[M+Na]+': (22.989218, 1), '[M+NH4]+': (18.033823, 1), '[M+K]+': (38.963158, 1),
    '[M-H2O+H]+': (-17.003289, 1), '[M+H-H2O]+': (-17.003289, 1), '[M]+': (-0.000549, 1),
    '[M-H]-': (-1.007276, 1), '[M+Cl]-': (34.969402, 1), '[M+CH2O2-H]-': (44.998201, 1), '[M+HCOO]-': (44.998201, 1),
    '[M+FA-H]-': (44.998201, 1), '[2M+H]+': (1.007276, 2), '[2M+Na]+': (22.989218, 2), '[2M-H]-': (-1.007276, 2)}


# ---------------------------------------------------------------- spectral kernels (copied from casmi.spectra)
@njit(cache=True, fastmath=True)
def _weights(it, power, ent_weight):
    n = len(it)
    p = np.empty(n, np.float64)
    s = 0.0
    for i in range(n):
        v = it[i] ** power
        p[i] = v; s += v
    if s <= 0:
        return p
    for i in range(n):
        p[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(n):
            if p[i] > 0:
                S -= p[i] * np.log(p[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(n):
                p[i] = p[i] ** w; s2 += p[i]
            if s2 > 0:
                for i in range(n):
                    p[i] /= s2
    return p


@njit(cache=True, fastmath=True)
def prep_query(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    thr = floor * mx
    c = 0
    for i in range(n):
        if it[i] >= thr:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thr:
            idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        k2.sort()
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float64)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]]
    return om, _weights(oi, power, ent_weight)


@njit(cache=True, fastmath=True)
def _entropy(qmz, qp, cmz, cp, tol, ppm_tol):
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    SA = 0.0
    for x in range(n):
        if qp[x] > 0:
            SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0:
            SB -= cp[x] * np.log(cp[x])
    SAB = 0.0
    i = 0; j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            v = qp[i] * 0.5; i += 1
        elif d > t:
            v = cp[j] * 0.5; j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5; i += 1; j += 1
        if v > 0:
            SAB -= v * np.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        j += 1
    s = 1.0 - (2.0 * SAB - SA - SB) / LOG4
    return min(max(s, 0.0), 1.0)


@njit(cache=True, fastmath=True)
def hybrid_sim(qmz, qp, cmz, cp, tol, ppm_tol, shift):
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    if shift > -1e-4 and shift < 1e-4:
        return _entropy(qmz, qp, cmz, cp, tol, ppm_tol)
    used = np.zeros(n, np.bool_)
    matched_c = np.zeros(m, np.float64)
    i = 0; j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            i += 1
        elif d > t:
            j += 1
        else:
            matched_c[j] = qp[i]; used[i] = True; i += 1; j += 1
    i = 0; j = 0
    while i < n and j < m:
        cm = cmz[j] + shift
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cm
        if d < -t:
            i += 1
        elif d > t:
            j += 1
        else:
            if (not used[i]) and matched_c[j] == 0.0:
                matched_c[j] = qp[i]; used[i] = True
            i += 1; j += 1
    SA = 0.0
    for x in range(n):
        if qp[x] > 0:
            SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0:
            SB -= cp[x] * np.log(cp[x])
    SAB = 0.0
    for j in range(m):
        v = (cp[j] + matched_c[j]) * 0.5
        if v > 0:
            SAB -= v * np.log(v)
    for i in range(n):
        if not used[i]:
            v = qp[i] * 0.5
            if v > 0:
                SAB -= v * np.log(v)
    s = 1.0 - (2.0 * SAB - SA - SB) / LOG4
    return min(max(s, 0.0), 1.0)


@njit(cache=True, fastmath=True)
def best_shift_sim(qmz, qp, rows, shift, off, allmz, allin, tol, ppm_tol, floor, topk, power, ent_weight):
    best = 0.0
    for k in range(len(rows)):
        a = off[rows[k]]; b = off[rows[k] + 1]
        if b <= a:
            continue
        cm, cp = prep_query(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0:
            continue
        v = hybrid_sim(qmz, qp, cm, cp, tol, ppm_tol, shift)
        if v > best:
            best = v
    return best


def merge_spectra(pairs, mz_tol=0.005):
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz, kind='mergesort'); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    return mz[keep], it[keep]


# ---------------------------------------------------------------- chemistry helpers
def _fp_packed(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles), NW), np.uint64)
    ok = np.zeros(len(smiles), bool)
    arr = np.zeros(NBITS, np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), arr)
        out[i] = np.packbits(arr, bitorder='little').view(np.uint64)
        ok[i] = True
    return out, ok


def _key14_mass(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, np.nan
    try:
        k = Chem.MolToInchiKey(m)[:14]
    except Exception:
        k = None
    return k, float(Descriptors.ExactMolWt(m))


def neutral_mass(prec, adduct):
    sh = ADDUCT_SHIFT.get(str(adduct))
    if sh is None or not np.isfinite(prec):
        return np.nan
    return (float(prec) - sh[0]) / sh[1]


# ---------------------------------------------------------------- library
class Library:
    def __init__(self, work, fp_cache=None, log=print, structs=None):
        t = time.time()
        work = Path(work)
        st = pd.read_parquet(structs or (work / 'train_structs.parquet'), columns=['sid', 'mass', 'key', 'smiles'])
        st = st[np.isfinite(st.mass.values)]
        fp, ok = None, None
        if fp_cache is not None and Path(fp_cache).is_file():
            d = np.load(fp_cache)
            if len(d['sid']) == len(st) and np.array_equal(d['sid'], st.sid.values):
                fp, ok = d['fp'], d['ok']
        if fp is None:
            fp, ok = _fp_packed(st.smiles.tolist())
            if fp_cache is not None:
                np.savez(fp_cache, sid=st.sid.values, fp=fp, ok=ok)
        o = np.argsort(st.mass.values, kind='mergesort')
        o = o[ok[o]]
        self.sid = st.sid.values[o].astype(np.int64)
        self.mass = st.mass.values[o].astype(np.float64)
        self.key = st.key.values[o].astype(str)
        self.fp = np.ascontiguousarray(fp[o])
        self.pop = np.bitwise_count(self.fp).sum(1).astype(np.float64)
        m = pd.read_parquet(work / 'spec_meta.parquet', columns=['sid', 'mode', 'adduct', 'n_clean'])
        m['row'] = np.arange(len(m), dtype=np.int64)
        m = m[(m.sid >= 0) & (m.n_clean >= 3)].copy()
        m['pri'] = (~m.adduct.isin(['[M+H]+', '[M-H]-'])).astype(np.int8)
        m = m.sort_values(['sid', 'mode', 'pri', 'n_clean'], ascending=[True, True, True, False])
        m = m.groupby(['sid', 'mode'], sort=False).head(PER_STRUCT).reset_index(drop=True)
        self.rep_sid = m.sid.values.astype(np.int64)
        self.rep_mode = m['mode'].values.astype(np.int64)
        self.rep_row = m.row.values.astype(np.int64)
        self.rep_start = np.searchsorted(self.rep_sid, np.arange(int(max(self.sid.max(), self.rep_sid.max())) + 2))
        self.off = np.asarray(np.load(work / 'spec_off.npy', mmap_mode='r'))
        self.mz = np.asarray(np.load(work / 'spec_mz.npy', mmap_mode='r'))
        self.it = np.asarray(np.load(work / 'spec_it.npy', mmap_mode='r'))
        log(f'[K01] library {len(self.sid)} structures, {len(m)} representative spectra ({time.time() - t:.0f}s)')

    def kn(self, smiles, M, qspec):
        """kn for each candidate SMILES; qspec = {mode: (qm, qp)}; M = query neutral mass."""
        a = np.searchsorted(self.mass, M - WIN, 'left'); b = np.searchsorted(self.mass, M + WIN, 'right')
        L = self.fp[a:b]; lpop = self.pop[a:b]; lsid = self.sid[a:b]; lkey = self.key[a:b]; lmass = self.mass[a:b]
        same_mass = np.abs(lmass - M) < ISO_DA
        fps, ok = _fp_packed(smiles)
        out = np.full(len(smiles), np.nan)
        cache = {}
        for k, s in enumerate(smiles):
            if not ok[k] or len(L) == 0:
                continue
            key, _ = _key14_mass(s)
            f = fps[k]
            inter = np.bitwise_count(L & f).sum(1).astype(np.float64)
            tan = inter / np.maximum(lpop + float(np.bitwise_count(f).sum()) - inter, 1.0)
            tan[same_mass] = -1.0
            if key is not None:
                tan[lkey == key] = -1.0
            n_take = min(TOPN + 5, len(tan))
            top = np.argpartition(-tan, n_take - 1)[:n_take]
            top = top[np.argsort(-tan[top], kind='mergesort')]
            top = top[tan[top] >= TAN_MIN][:TOPN]
            if len(top) == 0:
                continue
            sv = np.empty(len(top))
            for r, j in enumerate(top):
                j = int(j)
                if j not in cache:
                    sid = int(lsid[j]); r0, r1 = self.rep_start[sid], self.rep_start[sid + 1]
                    best = 0.0
                    for md, (qm, qp) in qspec.items():
                        rows = self.rep_row[r0:r1][self.rep_mode[r0:r1] == md]
                        if len(rows):
                            best = max(best, best_shift_sim(qm, qp, rows, M - float(lmass[j]), self.off, self.mz, self.it,
                                                            TOL, PPM, FLOOR, TOPK, POWER, ENTW))
                    cache[j] = best
                sv[r] = cache[j]
            w = tan[top] ** 4
            out[k] = float((w * sv).sum() / w.sum())
        return out


def query_spectra(rows):
    """rows: DataFrame of one molecule (ms2_mzs, ms2_normalized_intensities, ionization_mode, precursor_mz, adduct)."""
    out = {}
    for mode_name, g in rows.groupby(rows.ionization_mode.astype(str).str.lower()):
        md = 1 if mode_name.startswith('pos') else -1
        mm, ii = merge_spectra([(np.asarray(a, np.float64), np.asarray(b, np.float64))
                                for a, b in zip(g.ms2_mzs, g.ms2_normalized_intensities)])
        qm, qp = prep_query(mm, ii, FLOOR, TOPK, POWER, ENTW)
        if len(qm):
            out[md] = (qm, qp)
    return out


def rank_layer(smiles, kn, lam, keep):
    n = len(smiles)
    r = np.arange(1, n + 1, dtype=np.float64)
    v = np.asarray(kn, np.float64)
    okv = np.isfinite(v)
    z = np.zeros(n)
    if okv.sum() >= 2 and np.std(v[okv]) > 1e-12:
        z[okv] = (v[okv] - v[okv].mean()) / v[okv].std(ddof=1)
    sc = -np.log(r) + lam * z
    if keep:
        sc = np.where(r <= keep, 1e6 - r, sc)
    order = np.argsort(-sc, kind='mergesort')
    return [smiles[i] for i in order]


def apply(sub: pd.DataFrame, test: pd.DataFrame, work, lam, keep, fp_cache=None, max_seconds=3000, log=print):
    """sub: molecule_id, smiles (';'-joined ranked list). Returns (new_sub, audit DataFrame)."""
    t0 = time.time()
    lib = Library(work, fp_cache=fp_cache, log=log)
    by_mol = {str(k): g for k, g in test.groupby(test.molecule_id.astype(str))}
    rows, audit = [], []
    for i, (mid, lst) in enumerate(zip(sub.molecule_id.astype(str), sub.smiles)):
        cands = lst.split(';')
        info = dict(molecule_id=mid, n=len(cands), changed=False, top1_changed=False, reason='ok')
        try:
            if time.time() - t0 > max_seconds:
                raise TimeoutError('budget')
            g = by_mol.get(mid)
            if g is None or len(cands) < 2:
                raise ValueError('no spectra or short list')
            qspec = query_spectra(g)
            if not qspec:
                raise ValueError('no usable spectra')
            Ms = [neutral_mass(p, a) for p, a in zip(g.precursor_mz, g.adduct)]
            Ms = [x for x in Ms if np.isfinite(x)]
            M = float(np.median(Ms)) if Ms else _key14_mass(cands[0])[1]
            kn = lib.kn(cands, M, qspec)
            new = rank_layer(cands, kn, lam, keep)
            assert sorted(new) == sorted(cands)
            info.update(changed=new != cands, top1_changed=new[0] != cands[0], cover=float(np.isfinite(kn).mean()))
        except Exception as exc:
            new = cands
            info['reason'] = type(exc).__name__ + ':' + str(exc)[:80]
        rows.append((mid, ';'.join(new)))
        audit.append(info)
        if (i + 1) % 50 == 0:
            log(f'[K01] {i + 1}/{len(sub)} molecules ({time.time() - t0:.0f}s)')
    out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    return out, pd.DataFrame(audit)

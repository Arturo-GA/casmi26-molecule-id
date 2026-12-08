"""Deployable per-candidate signals of experiments/sigbench_20261202 for the iso layer (isolayer_0520, 3-dic-2026).

Recomputes, for new candidate structures of new query spectra (no labels), exactly the 10 per-candidate columns the
benchmark stored in data/signals/*.parquet:

  fr_pub       public MetFrag-lite re-scorer (data/aux/frag_rescore.py, DEFAULT_CFG): mean explained-intensity share
  np_likeness  RDKit Contrib NP_Score (Ertl 2008) from the SMILES (np_rdkit.py); model publicnp.model.gz in the state
  bt_llr       signals_bt (hshift 1): bond-type truth-rate LLR vs chance, mean over cleavages, max over spectra
  bt_nb        signals_bt: naive-Bayes truth-vs-decoy LLR summed over cleavages, mean over spectra
  btml_nb      signals_btml: LightGBM truth / decoy cleavage models, naive-Bayes LLR summed over bonds, mean over spectra
  fr_llr       signals_frag: 1-cut fragment observation LLR (pt 0.35 vs peak density), max over spectra
  fr_prec1     signals_frag: fraction of 1-cut fragments observed, max over spectra
  kn_w4        signals_knn (K01): tan^4-weighted mean spectral match of the 10 nearest library structures
  kn_max       signals_knn: max tan * s over those neighbours
  kx_xiso      run_knn_robust agg(xiso=True): kn_w4 after dropping, from the same 10 neighbours, those whose library
               structure mass is within 0.01 Da of the query target (no backfill)

Learned state (fit_state): the bt rate tables and the two btml LightGBM models, fitted on ALL F-panel S2 training
rows exactly as the bench fitted the state it applied to P-panel queries (fold 'P'). fr_llr / fr_prec1 use fixed
constants (no corpus statistics), fr_pub / np_likeness / K01 have no fitted state (K01 needs the spectrum library).

Exactness. Every numeric kernel is a verbatim copy of the bench / engine code (casmi.chem, casmi.frag,
casmi.spectra, signals_frag, signals_bt, signals_btml, signals_knn, frag_rescore, npscorer) with the same numba
decorators; the order of spectra, bonds and neighbours and the reductions (numpy sums, np.bincount, pandas groupby
sums / means) are the same as in the bench, so with the same library versions the values are bit-identical, with one
exception: the casmi.spectra similarity kernels are numba fastmath code, and a spectral match with no matched peak
(true value 0) comes out as a cancellation residue (|s| <= ~3e-15) whose last bits depend on the machine code numba
produced (fresh JIT vs cache load, CPU). Those residues move kn_w4 / kx_xiso by <= ~1e-15 (see test_deploy_signals.py
and parity_deploy_signals.json). Deliberate choices where the bench definition is quirky are listed in
DEFINITION_NOTES.

Inputs of compute():
  cands     DataFrame: qid, smiles, key (InChIKey14 score key of the pool), optional train_sid (else derived from the
            structs 'key' column exactly as the bench pool had it), optional formula / cmass (unused)
  spectra   DataFrame in the bench spectra.parquet format: qid, adduct, mode (+1/-1), prec, ce, instr, mz, it
            (cleaned peaks as casmi.build.build_spec_cache; spectra_from_competition() builds it from test.parquet
            rows). Row order inside a query matters for the means (fr_pub, bt_nb, btml_nb): keep the natural order.
  queries   optional DataFrame: qid, target. The bench query target is the nanmedian of casmi.chem.neutral_mass(prec,
            adduct) over the query spectra (equal for all 2827 bench queries); None / missing / NaN -> computed that
            way (query_targets()), for the K01 window and the kx_xiso 0.01 Da test.
Output: DataFrame aligned with cands.index, float64 columns COLUMNS (NaN where not computable).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import numba
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - pure-python fallback (slow; fastmath kernels then only approximately equal)
    numba = None
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
    prange = range

_NB_CACHE = os.environ.get('ISOLAYER_NUMBA_CACHE', '1') != '0'

FORMAT_VERSION = 1
COLUMNS = ['fr_pub', 'np_likeness', 'bt_llr', 'bt_nb', 'btml_nb', 'fr_llr', 'fr_prec1', 'kn_w4', 'kn_max', 'kx_xiso']
KNN_COLS = ('kn_w4', 'kn_max', 'kx_xiso')
DEFINITION_NOTES = [
    'K01 self-exclusion: the library structure whose inchikey14 equals the candidate key (first in mass order) and the '
    'library structure with the candidate train_sid; other library entries with the same score key (tautomers) stay '
    'eligible, as in signals_knn.',
    'train_sid missing in cands: derived as the first structs row (file order) with structs.key == cand key; on the '
    'bench this reproduces cands.train_sid for 100% of rows.',
    'Query target = nanmedian of neutral_mass(prec, adduct) over the query spectra (the bench q.target, identical for '
    'all 2827 bench queries, none NaN). A NaN / missing target is replaced by that value for both the K01 window '
    '(as signals_knn) and the kx_xiso 0.01 Da test (run_knn_robust would have dropped nothing; never happened on the '
    'bench).',
    'Bond types unseen in the bt training rows get the smoothed global rates (zero counts), as in signals_bt.',
    'K01 spectral match s is casmi.spectra.search_shift (numba fastmath). For a neighbour with no matched peak the exact '
    'value is 0 but the kernel returns a residue of |s| <= ~3e-15 whose last bits depend on the compiled machine code '
    '(fresh JIT vs numba cache load, CPU); the bench detail itself mixes such variants. kn_w4 / kx_xiso inherit '
    'differences of <= ~1e-15; kn_max, neighbour sets and Tanimoto values are unaffected. compute() warms the kernels '
    'up in the parent process before starting workers so that all workers of a run load the same cached code.',
]

# =====================================================================================================================
# casmi.chem (verbatim subset)
# =====================================================================================================================
MASS = dict(
    C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
    S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
    Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213,
    Li=7.01600455, Mg=23.985041700, Ca=39.96259098, Fe=55.9349375, Cu=62.9295975,
    Zn=63.9291422, As=74.9215965, Al=26.98153863, Co=58.933195, Mn=54.9380451,
    Ni=57.9353429, Cr=51.9405075, Sn=119.9021947, Hg=201.970643, Pt=194.9647911,
    Au=196.9665687, Ag=106.905097, Ti=47.9479463, V=50.9439595, Ge=73.9211778,
    Te=129.9062244, Sb=120.9038157, Bi=208.9803987, Ba=137.9052472, Sr=87.9056121,
    Rb=84.911789738, Cs=132.905451933, Be=9.0121822, Ga=68.9255736, W=183.9509312,
    Mo=97.9054082, Pb=207.9766521, Tl=204.9744275, Cd=113.9033585, Zr=89.9047044,
    Pd=105.903486, Rh=102.905504, Ru=101.9043493, Ir=192.9629264, Os=191.9614807,
    Re=186.9557531, Nb=92.9063781, Y=88.9058483, Sc=44.9559119, La=138.9063533,
    Ce=139.9054387, Nd=141.9077233, Eu=152.9212303, Gd=157.9241039, Tb=158.9253468,
    Dy=163.9291748, Ho=164.9303221, Er=165.9302931, Tm=168.9342133, Yb=173.9388621,
    Lu=174.9407718, Th=232.0380553, U=238.0507882, Hf=179.94655, Ta=180.9479958,
    In=114.903878, Xe=131.9041535, Kr=83.911507, Ar=39.9623831225, Ne=19.9924401754,
    He=4.00260325415, D=2.0141017778,
)
ELECTRON = 0.00054857990
H2O = 2 * MASS['H'] + MASS['O']
NH3 = MASS['N'] + 3 * MASS['H']
PROTON = MASS['H'] - ELECTRON


def _ad(n, z, formula_delta, sign):
    return (n, z, formula_delta - sign * z * ELECTRON, sign)


_H = MASS['H']; _C = MASS['C']; _N = MASS['N']; _O = MASS['O']
ADDUCTS = {
    "[M+H]+": _ad(1, 1, _H, +1),
    "[M+NH4]+": _ad(1, 1, _N + 4 * _H, +1),
    "[M+Na]+": _ad(1, 1, MASS['Na'], +1),
    "[M+K]+": _ad(1, 1, MASS['K'], +1),
    "[M+Li]+": _ad(1, 1, MASS['Li'], +1),
    "[M-H2O+H]+": _ad(1, 1, _H - H2O, +1),
    "[M-2H2O+H]+": _ad(1, 1, _H - 2 * H2O, +1),
    "[M-H2O]+": _ad(1, 1, -H2O, +1),
    "[M]+": _ad(1, 1, 0.0, +1),
    "[M+2H]2+": _ad(1, 2, 2 * _H, +1),
    "[M+3H]3+": _ad(1, 3, 3 * _H, +1),
    "[M+H+Na]2+": _ad(1, 2, _H + MASS['Na'], +1),
    "[M+HNa]2+": _ad(1, 2, _H + MASS['Na'], +1),
    "[M+2Na]2+": _ad(1, 2, 2 * MASS['Na'], +1),
    "[M+2Na-H]+": _ad(1, 1, 2 * MASS['Na'] - _H, +1),
    "[M+Ca]2+": _ad(1, 2, MASS['Ca'], +1),
    "[M+CH3OH+H]+": _ad(1, 1, _H + _C + 4 * _H + _O, +1),
    "[M+CH3CN+H]+": _ad(1, 1, _H + 2 * _C + 3 * _H + _N, +1),
    "[M+CH3CN+Na]+": _ad(1, 1, MASS['Na'] + 2 * _C + 3 * _H + _N, +1),
    "[M+C2H4N]+": _ad(1, 1, 2 * _C + 4 * _H + _N, +1),
    "[M+CH5O]+": _ad(1, 1, _C + 5 * _H + _O, +1),
    "[M-H2N]+": _ad(1, 1, -(_N + 2 * _H), +1),
    "[M-NH3+H]+": _ad(1, 1, _H - NH3, +1),
    "[M-H5O3]+": _ad(1, 1, -(5 * _H + 3 * _O), +1),
    "[M-CH3]+": _ad(1, 1, -(_C + 3 * _H), +1),
    "[M+H-CH3]+": _ad(1, 1, _H - (_C + 3 * _H), +1),
    "[M-H]-": _ad(1, 1, -_H, -1),
    "[M-2H]-": _ad(1, 1, -2 * _H, -1),
    "[M-2H]2-": _ad(1, 2, -2 * _H, -1),
    "[M-H2]2-": _ad(1, 2, -2 * _H, -1),
    "[M]-": _ad(1, 1, 0.0, -1),
    "[M-H2O-H]-": _ad(1, 1, -_H - H2O, -1),
    "[M+CH2O2-H]-": _ad(1, 1, _C + 2 * _H + 2 * _O - _H, -1),
    "[M+HCOO]-": _ad(1, 1, _C + 2 * _H + 2 * _O - _H, -1),
    "[M+C2H4O2-H]-": _ad(1, 1, 2 * _C + 4 * _H + 2 * _O - _H, -1),
    "[M+CH3COO]-": _ad(1, 1, 2 * _C + 4 * _H + 2 * _O - _H, -1),
    "[M+Cl]-": _ad(1, 1, MASS['Cl'], -1),
    "[M+Br]-": _ad(1, 1, MASS['Br'], -1),
    "[M+Na-2H]-": _ad(1, 1, MASS['Na'] - 2 * _H, -1),
    "[M+K-2H]-": _ad(1, 1, MASS['K'] - 2 * _H, -1),
    "[M+Na-H2]-": _ad(1, 1, MASS['Na'] - 2 * _H, -1),
    "[M+K-H2]-": _ad(1, 1, MASS['K'] - 2 * _H, -1),
    "[M-CH3]-": _ad(1, 1, -(_C + 3 * _H), -1),
    "[M-C3H6NO2]-": _ad(1, 1, -(3 * _C + 6 * _H + _N + 2 * _O), -1),
    "[M+C2F3O2]-": _ad(1, 1, 2 * _C + 3 * MASS['F'] + 2 * _O, -1),
    "[M+CF3COO]-": _ad(1, 1, 2 * _C + 3 * MASS['F'] + 2 * _O, -1),
    "[2M+H]+": _ad(2, 1, _H, +1),
    "[2M+Na]+": _ad(2, 1, MASS['Na'], +1),
    "[2M+K]+": _ad(2, 1, MASS['K'], +1),
    "[2M+NH4]+": _ad(2, 1, _N + 4 * _H, +1),
    "[2M+Ca]2+": _ad(2, 2, MASS['Ca'], +1),
    "[2M-H]-": _ad(2, 1, -_H, -1),
    "[2M+CH2O2-H]-": _ad(2, 1, _C + 2 * _H + 2 * _O - _H, -1),
    "[2M+C2H4O2-H]-": _ad(2, 1, 2 * _C + 4 * _H + 2 * _O - _H, -1),
    "[2M+Na-2H]-": _ad(2, 1, MASS['Na'] - 2 * _H, -1),
    "[2M+Cl]-": _ad(2, 1, MASS['Cl'], -1),
    "[3M+H]+": _ad(3, 1, _H, +1),
    "[3M+Na]+": _ad(3, 1, MASS['Na'], +1),
    "[3M-H]-": _ad(3, 1, -_H, -1),
}
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def neutral_mass(mz, adduct) -> np.ndarray:
    """casmi.chem.neutral_mass: neutral monoisotopic mass of M from precursor m/z and adduct string(s)."""
    mz = np.asarray(mz, dtype=np.float64)
    ad = np.asarray(adduct, dtype=object)
    out = np.full(len(mz), np.nan)
    for a, (n, z, d, _) in ADDUCTS.items():
        m = ad == a
        if m.any():
            out[m] = (mz[m] * z - d) / n
    return out


_RD = {}


def _Chem():
    if 'Chem' not in _RD:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _RD['Chem'] = Chem
    return _RD['Chem']


# =====================================================================================================================
# casmi.frag (verbatim subset): heavy-atom graph, <=2-cut fragment masses, ion deltas
# =====================================================================================================================
H_MASS = MASS['H']


def _frag_mol_graph(smiles):
    """casmi.frag.mol_graph: (atom masses incl. implicit H, bonds (E,2) int32) or None."""
    Chem = _Chem()
    if not isinstance(smiles, str):
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    n = m.GetNumAtoms()
    w = np.zeros(n, np.float64)
    for a in m.GetAtoms():
        sym = a.GetSymbol()
        if sym not in MASS:
            return None
        w[a.GetIdx()] = MASS[sym] + a.GetTotalNumHs() * H_MASS
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()], np.int32).reshape(-1, 2)
    return w, bonds


@njit(cache=_NB_CACHE)
def _components(n, bonds, drop1, drop2, comp):
    for i in range(n):
        comp[i] = -1
    E = bonds.shape[0]
    ncomp = 0
    stack = np.empty(n, np.int64)
    for s in range(n):
        if comp[s] >= 0:
            continue
        top = 0
        stack[top] = s; top += 1
        comp[s] = ncomp
        while top > 0:
            top -= 1
            u = stack[top]
            for e in range(E):
                if e == drop1 or e == drop2:
                    continue
                a = bonds[e, 0]; b = bonds[e, 1]
                v = -1
                if a == u:
                    v = b
                elif b == u:
                    v = a
                if v >= 0 and comp[v] < 0:
                    comp[v] = ncomp
                    stack[top] = v; top += 1
        ncomp += 1
    return ncomp


@njit(cache=_NB_CACHE)
def fragment_masses(w, bonds, max_depth, max_out):
    """casmi.frag.fragment_masses: all fragment masses (incl. parent), <= max_depth removals, rounded 1e-3, unique."""
    n = len(w); E = bonds.shape[0]
    out = np.empty(max_out, np.float64)
    k = 0
    tot = 0.0
    for i in range(n):
        tot += w[i]
    out[k] = tot; k += 1
    comp = np.empty(n, np.int32)
    cm = np.empty(n, np.float64)
    if E > 0:
        for e1 in range(E):
            nc = _components(n, bonds, e1, -1, comp)
            if nc > 1:
                for c in range(nc):
                    cm[c] = 0.0
                for i in range(n):
                    cm[comp[i]] += w[i]
                for c in range(nc):
                    if k < max_out:
                        out[k] = cm[c]; k += 1
            if max_depth >= 2:
                for e2 in range(e1 + 1, E):
                    nc2 = _components(n, bonds, e1, e2, comp)
                    if nc2 > 1:
                        for c in range(nc2):
                            cm[c] = 0.0
                        for i in range(n):
                            cm[comp[i]] += w[i]
                        for c in range(nc2):
                            if k < max_out:
                                out[k] = cm[c]; k += 1
    res = out[:k]
    r = np.empty(k, np.float64)
    for i in range(k):
        r[i] = np.floor(res[i] * 1000.0 + 0.5) / 1000.0
    r.sort()
    u = np.empty(k, np.float64)
    m = 0
    for i in range(k):
        if i == 0 or r[i] != r[i - 1]:
            u[m] = r[i]; m += 1
    return u[:m]


def ion_deltas(adduct):
    """casmi.frag.ion_deltas: mass offsets neutral fragment -> fragment ion for the precursor adduct."""
    n, z, d, sign = ADDUCTS.get(adduct, ADDUCTS['[M+H]+' if adduct.endswith('+') else '[M-H]-'])
    if sign > 0:
        out = [PROTON]
        if 'Na' in adduct:
            out.append(MASS['Na'] - ELECTRON)
        if 'K' in adduct:
            out.append(MASS['K'] - ELECTRON)
        if 'NH4' in adduct:
            out.append(MASS['N'] + 4 * H_MASS - ELECTRON)
        return out
    else:
        out = [-PROTON]
        if 'Cl' in adduct:
            out.append(MASS['Cl'] + ELECTRON)
        if 'CH2O2' in adduct or 'HCOO' in adduct:
            out.append(MASS['C'] + 2 * H_MASS + 2 * MASS['O'] - PROTON)
        return out


# =====================================================================================================================
# casmi.spectra (verbatim subset): cleaning, entropy weights, hybrid shifted entropy search, merge
# =====================================================================================================================
LOG4 = np.log(4.0)


@njit(cache=_NB_CACHE)
def clean_peaks(mz, it, prec_mz, floor, topk, max_over_prec):
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float32)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]] / mx
    o = np.argsort(om)
    om2 = np.empty(c, np.float32)
    oi2 = np.empty(c, np.float32)
    for i in range(c):
        om2[i] = om[o[i]]
        oi2[i] = oi[o[i]]
    return om2, oi2


@njit(cache=_NB_CACHE, fastmath=True)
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


@njit(cache=_NB_CACHE, fastmath=True)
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


@njit(cache=_NB_CACHE, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol, ppm_tol):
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
    if s < 0.0:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s


@njit(cache=_NB_CACHE, fastmath=True)
def hybrid_sim(qmz, qp, cmz, cp, tol, ppm_tol, shift):
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    if shift > -1e-4 and shift < 1e-4:
        return entropy_sim(qmz, qp, cmz, cp, tol, ppm_tol)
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
    if s < 0.0:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s


@njit(cache=_NB_CACHE, fastmath=True, parallel=True)
def search_shift(qmz, qp, cand, shift, off, allmz, allin, tol, ppm_tol, floor, topk, power, ent_weight):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]
        a = off[c]; b = off[c + 1]
        if b <= a:
            continue
        cm, cp = prep_query(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0:
            continue
        out[k] = hybrid_sim(qmz, qp, cm, cp, tol, ppm_tol, shift[k])
    return out


def merge_spectra(pairs, mz_tol=0.005, max_peaks=None):
    """casmi.spectra.merge_spectra (float32 output, default quicksort: kept as in the engine)."""
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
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
    mz, it = mz[keep], it[keep]
    if max_peaks is not None and len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]; top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)


def warmup_kernels():
    """Compiles (or loads from numba's cache) the fastmath spectral kernels with exactly the argument types K01 uses
    (query prep_query on float64 arrays; search_shift with read-only memory-mapped off / mz / it), so that worker
    processes started afterwards load one cached machine code instead of compiling their own variants."""
    if not HAVE_NUMBA:
        return
    qm, qp = prep_query(np.array([100.0, 150.0, 200.0]), np.array([1.0, 0.5, 0.25]), FLOOR, TOPK, POWER, ENTW)
    off = np.array([0, 3], np.int64)
    mz = np.array([100.0, 150.0, 201.0], np.float32)
    it = np.array([1.0, 0.4, 0.2], np.float32)
    for a in (off, mz, it):
        a.setflags(write=False)
    search_shift(qm, qp, np.array([0], np.int64), np.array([1.0]), off, mz, it, TOL, PPM, FLOOR, TOPK, POWER, ENTW)


# =====================================================================================================================
# signals_frag (verbatim subset): peak preparation, fragment-hit kernel, 1-cut fragments
# =====================================================================================================================
TOL_DA, TOL_PPM = 0.01, 15.0


@njit(cache=_NB_CACHE)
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


def _frag1_of(smiles, cache):
    """1-cut fragment masses of signals_frag.frags_of (the depth-2 list is not needed for fr_prec1 / fr_llr)."""
    r = cache.get(smiles)
    if r is not None:
        return r
    g = _frag_mol_graph(smiles)
    if g is None:
        r = np.zeros(0)
    else:
        w, bonds = g
        if len(bonds) == 0:
            r = np.array([w.sum()])
        else:
            r = fragment_masses(w, bonds, 1, 20000)
    cache[smiles] = r
    return r


# =====================================================================================================================
# frag_rescore (public MetFrag-lite re-scorer behind fr_pub; verbatim, DEFAULT_CFG)
# =====================================================================================================================
FR_AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
          'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
          'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
_FR_H = FR_AMU['H']
_FR_E = 0.00054857990
_FR_PROTON = _FR_H - _FR_E
_FR_NH4 = FR_AMU['N'] + 4 * _FR_H
_FR_FORMATE = FR_AMU['C'] + 2 * _FR_H + 2 * FR_AMU['O']
FR_CARRIERS = {
    '[M+H]+': (_FR_PROTON,), '[M-H2O+H]+': (_FR_PROTON,), '[M-2H2O+H]+': (_FR_PROTON,),
    '[M+NH4]+': (_FR_PROTON, _FR_NH4 - _FR_E), '[M+Na]+': (_FR_PROTON, FR_AMU['Na'] - _FR_E),
    '[M+K]+': (_FR_PROTON, FR_AMU['K'] - _FR_E),
    '[M-H]-': (-_FR_PROTON,), '[M-H2O-H]-': (-_FR_PROTON,), '[M+CH2O2-H]-': (-_FR_PROTON, _FR_FORMATE - _FR_PROTON),
    '[M+Cl]-': (-_FR_PROTON, FR_AMU['Cl'] + _FR_E),
}
FR_DEFAULT_CFG = dict(w1=1.0, w2=0.6, w3=0.3, intensity='linear', mz_power=0.0, tol=0.005,
                      h_shifts=tuple(range(-2, 4)), max_breaks=2, max_bonds_2=100, max_bonds_3=40)


@njit(cache=_NB_CACHE, nogil=True)
def _fr_find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=_NB_CACHE, nogil=True)
def _fr_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, k):
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]:
            continue
        ra = _fr_find(parent, ea[e])
        rb = _fr_find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n):
        r = _fr_find(parent, a)
        acc[r] += w[a]
    for a in range(n):
        if parent[a] == a:
            out_m[cnt] = acc[a]
            out_k[cnt] = k
            cnt += 1
    return cnt


@njit(cache=_NB_CACHE, nogil=True)
def _fr_enumerate(n, w, ea, eb, max_breaks, base_components):
    nb = ea.shape[0]
    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    n3 = nb * (nb - 1) * (nb - 2) // 6 if max_breaks >= 3 else 0
    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2 + (base_components + 3) * n3
    out_m = np.empty(cap, np.float64)
    out_k = np.empty(cap, np.int8)
    parent = np.empty(n, np.int64)
    acc = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cnt = 0
    for i in range(nb):
        removed[i] = True
        cnt = _fr_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True
                cnt = _fr_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2)
                if max_breaks >= 3:
                    for l in range(j + 1, nb):
                        removed[l] = True
                        cnt = _fr_emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 3)
                        removed[l] = False
                removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt]


def _fr_mol_graph(smi):
    Chem = _Chem()
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    except Exception:
        m = None
    if m is None or m.GetNumAtoms() == 0:
        return None
    pt = Chem.GetPeriodicTable()
    w = np.empty(m.GetNumAtoms(), np.float64)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        am = FR_AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        w[a.GetIdx()] = am + a.GetTotalNumHs() * _FR_H
    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
    return w, ea, eb, len(Chem.GetMolFrags(m))


def _fr_fragment_levels(smi, max_breaks=2, max_bonds_2=100, max_bonds_3=40):
    g = _fr_mol_graph(smi)
    if g is None:
        return None
    w, ea, eb, npieces = g
    nb = len(ea)
    mb = int(max_breaks)
    if mb >= 3 and nb > max_bonds_3:
        mb = 2
    if mb >= 2 and nb > max_bonds_2:
        mb = 1
    levels = [np.array([w.sum()])]
    if npieces > 1:
        Chem = _Chem()
        m = Chem.MolFromSmiles(smi)
        levels = [np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in Chem.GetMolFrags(m)]]))]
    if nb == 0:
        return levels + [np.zeros(0) for _ in range(int(max_breaks))]
    fm, fk = _fr_enumerate(len(w), w, ea, eb, mb, npieces)
    fm = np.concatenate([levels[0], fm])
    fk = np.concatenate([np.zeros(len(levels[0]), np.int8), fk])
    key = np.round(fm, 5)
    order = np.lexsort((fk, key))
    key, fm, fk = key[order], fm[order], fk[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    fm, fk = fm[first], fk[first]
    return [np.sort(fm[fk == k]) for k in range(int(max_breaks) + 1)]


def _fr_carriers(adduct, mode):
    c = FR_CARRIERS.get(adduct)
    if c is not None:
        return c
    if isinstance(adduct, str) and adduct.endswith('-'):
        return (-_FR_PROTON,)
    if isinstance(adduct, str) and adduct.endswith('+'):
        return (_FR_PROTON,)
    return (_FR_PROTON,) if (mode or 1) > 0 else (-_FR_PROTON,)


def _fr_prep_spectrum(s, c):
    mz = np.asarray(s.get('mz', ()), np.float64).ravel()
    it = np.asarray(s.get('it', ()), np.float64).ravel()
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    p = c['intensity']
    iw = it if p == 'linear' else np.sqrt(it) if p == 'sqrt' else it ** float(p)
    if c['mz_power']:
        prec = float(s.get('prec') or mz.max())
        iw = iw * (mz / prec) ** float(c['mz_power'])
    tot = iw.sum()
    if not tot > 0:
        return None
    shifts = np.array([car + dh * _FR_H for car in _fr_carriers(s.get('adduct'), s.get('mode')) for dh in c['h_shifts']])
    q = (mz[None, :] - shifts[:, None]).ravel()
    return iw / tot, q, len(shifts), len(mz)


def _fr_score_spectrum(levels, weights, prep, tol):
    iw, q, ns, npk = prep
    best = np.zeros(npk)
    for arr, wt in zip(levels, weights):
        if len(arr) == 0 or wt <= 0:
            continue
        a = np.searchsorted(arr, q - tol, 'left')
        b = np.searchsorted(arr, q + tol, 'right')
        hit = (b > a).reshape(ns, npk).any(axis=0)
        best = np.where(hit & (wt > best), wt, best)
    return float(iw @ best)


def _fr_levels_cached(smi, c, cache):
    key = (smi, int(c['max_breaks']), int(c['max_bonds_2']), int(c['max_bonds_3']))
    if cache is not None and key in cache:
        return cache[key]
    try:
        lv = _fr_fragment_levels(smi, c['max_breaks'], c['max_bonds_2'], c['max_bonds_3'])
    except Exception:
        lv = None
    if cache is not None:
        cache[key] = lv
    return lv


def fr_score_molecule(spectra, cand_smiles, cache=None):
    """frag_rescore.score_molecule with DEFAULT_CFG: one score per candidate (None if the SMILES does not parse)."""
    c = dict(FR_DEFAULT_CFG)
    cache = {} if cache is None else cache
    weights = [1.0, float(c['w1']), float(c['w2']), float(c['w3'])][: int(c['max_breaks']) + 1]
    preps = [p for p in (_fr_prep_spectrum(s, c) for s in (spectra or [])) if p is not None]
    tol = float(c['tol'])
    out = []
    for smi in cand_smiles:
        lv = _fr_levels_cached(smi, c, cache)
        if lv is None:
            out.append(None)
            continue
        if not preps:
            out.append(0.0)
            continue
        out.append(float(np.mean([_fr_score_spectrum(lv, weights, p, tol) for p in preps])))
    return out


# =====================================================================================================================
# signals_bt.cleavages and signals_btml.bond_table (verbatim; their own mass table, O = 15.99491461956)
# =====================================================================================================================
BT_MASS = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
           'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
           'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668}
BOND_FEATS = ['z_s', 'z_l', 'ar_s', 'ar_l', 'ring_s', 'ring_l', 'rsz_s', 'rsz_l', 'deg_s', 'deg_l', 'hs_s', 'hs_l',
              'order', 'conj', 'co_s', 'co_l', 'ester', 'amide', 'ether', 'gly', 'benzyl', 'n_small', 'm_small',
              'het_small', 'rdb_small', 'bn_small', 'het_large', 'bn_large', 'frac_small', 'n_total']
CTX_FEATS = ['mode', 'ce', 'adduct', 'instr', 'prec', 'npk']
BTML_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+Cl]-', '[M+K]+',
                '[M-2H2O+H]+', '[M-H2O-H]-']
BT_HSHIFT = 1
BT_PSEUDO = 20


def cleavages(smi):
    """signals_bt.cleavages: (massA, massB, key, smaller-side heavy atoms) for every non-ring bond, or None."""
    Chem = _Chem()
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    atoms = list(m.GetAtoms())
    n = len(atoms)
    am = np.array([BT_MASS.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * BT_MASS['H'] for a in atoms])
    total = am.sum()
    nbrs = [[x.GetIdx() for x in a.GetNeighbors()] for a in atoms]
    is_co = [any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == 'O'
                 for b in a.GetBonds()) for a in atoms]
    anomeric = [a.GetSymbol() == 'C' and a.IsInRing() and sum(1 for x in a.GetNeighbors() if x.GetSymbol() == 'O') >= 2
                for a in atoms]
    mA, mB, keys, small_n = [], [], [], []
    for b in m.GetBonds():
        if b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        seen = {i}
        stack = [i]
        while stack:
            u = stack.pop()
            for v in nbrs[u]:
                if (u == i and v == j) or (u == j and v == i):
                    continue
                if v not in seen:
                    seen.add(v); stack.append(v)
        idx = np.fromiter(seen, int)
        a_mass = float(am[idx].sum())
        na = len(idx)
        a1, a2 = atoms[i], atoms[j]
        e1 = a1.GetSymbol() + ('a' if a1.GetIsAromatic() else '')
        e2 = a2.GetSymbol() + ('a' if a2.GetIsAromatic() else '')
        es = '-'.join(sorted([e1, e2]))
        order = str(b.GetBondType())[0]
        ringconn = int(a1.IsInRing()) + int(a2.IsInRing())
        alpha = int(is_co[i] or is_co[j])
        gly = int((anomeric[i] and a2.GetSymbol() == 'O') or (anomeric[j] and a1.GetSymbol() == 'O'))
        small = min(na, n - na)
        sb = 0 if small == 1 else 1 if small <= 3 else 2 if small <= 6 else 3
        mA.append(a_mass); mB.append(total - a_mass)
        keys.append(f'{es}|{order}|{ringconn}|{alpha}|{gly}|{sb}')
        small_n.append(small)
    return np.array(mA), np.array(mB), keys, np.array(small_n)


def bond_table(smi):
    """signals_btml.bond_table: (massA, massB, features[nb, len(BOND_FEATS)]) for every non-ring bond, or None."""
    Chem = _Chem()
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    atoms = list(m.GetAtoms())
    n = len(atoms)
    hs = np.array([a.GetTotalNumHs() for a in atoms], np.int64)
    am = np.array([BT_MASS.get(a.GetSymbol(), 0.0) + hs[i] * BT_MASS['H'] for i, a in enumerate(atoms)])
    total = am.sum()
    nbrs = [[x.GetIdx() for x in a.GetNeighbors()] for a in atoms]
    ri = m.GetRingInfo()
    rsz = np.array([min([len(r) for r in ri.AtomRings() if a.GetIdx() in r], default=0) for a in atoms])
    is_co = np.array([a.GetSymbol() == 'C' and any(b.GetBondType() == Chem.BondType.DOUBLE and
                                                   b.GetOtherAtom(a).GetSymbol() == 'O' for b in a.GetBonds())
                      for a in atoms])
    anomeric = np.array([a.GetSymbol() == 'C' and a.IsInRing() and
                         sum(1 for x in a.GetNeighbors() if x.GetSymbol() == 'O') >= 2 for a in atoms])
    sym = [a.GetSymbol() for a in atoms]
    het = np.array([s not in ('C', 'H') for s in sym])
    basic_n = np.array([s == 'N' and not a.GetIsAromatic() and not any(is_co[x] for x in nbrs[a.GetIdx()])
                        and a.GetHybridization() == Chem.HybridizationType.SP3 for s, a in zip(sym, atoms)])
    halo = np.array([s in ('F', 'Cl', 'Br', 'I') for s in sym])
    nC = np.array([s == 'C' for s in sym]); nN = np.array([s in ('N', 'P') for s in sym])
    mA, mB, rows = [], [], []
    for b in m.GetBonds():
        if b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        seen = {i}; stack = [i]
        while stack:
            u = stack.pop()
            for v in nbrs[u]:
                if (u == i and v == j) or (u == j and v == i):
                    continue
                if v not in seen:
                    seen.add(v); stack.append(v)
        side_i = np.zeros(n, bool); side_i[list(seen)] = True
        if side_i.sum() <= n - side_i.sum():
            s_, l_, small = i, j, side_i
        else:
            s_, l_, small = j, i, ~side_i
        large = ~small
        a_s, a_l = atoms[s_], atoms[l_]
        ms = float(am[small].sum())
        c_ = nC[small].sum(); h_ = hs[small].sum() + 1; n_ = nN[small].sum(); x_ = halo[small].sum()
        rdb = c_ - (h_ + x_) / 2 + n_ / 2 + 1
        sym_pair = {sym[s_], sym[l_]}
        ester = int(sym_pair == {'C', 'O'} and (is_co[s_] or is_co[l_]))
        amide = int(sym_pair == {'C', 'N'} and (is_co[s_] or is_co[l_]))
        ether = int(sym_pair == {'C', 'O'} and not ester and atoms[s_ if sym[s_] == 'O' else l_].GetDegree() == 2)
        gly = int((anomeric[s_] and sym[l_] == 'O') or (anomeric[l_] and sym[s_] == 'O'))
        benzyl = int((a_s.GetIsAromatic() and sym[l_] == 'C' and not a_l.GetIsAromatic()) or
                     (a_l.GetIsAromatic() and sym[s_] == 'C' and not a_s.GetIsAromatic()))
        bt = b.GetBondType()
        order = 1.0 if bt == Chem.BondType.SINGLE else 2.0 if bt == Chem.BondType.DOUBLE else \
            3.0 if bt == Chem.BondType.TRIPLE else 1.5
        rows.append([a_s.GetAtomicNum(), a_l.GetAtomicNum(), int(a_s.GetIsAromatic()), int(a_l.GetIsAromatic()),
                     int(a_s.IsInRing()), int(a_l.IsInRing()), rsz[s_], rsz[l_], a_s.GetDegree(), a_l.GetDegree(),
                     hs[s_], hs[l_], order, int(b.GetIsConjugated()), int(is_co[s_]), int(is_co[l_]), ester, amide,
                     ether, gly, benzyl, int(small.sum()), ms, int(het[small].sum()), rdb, int(basic_n[small].sum()),
                     int(het[large].sum()), int(basic_n[large].sum()), ms / max(total, 1e-9), n])
        mA.append(ms); mB.append(total - ms)
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros((0, len(BOND_FEATS)), np.float32)
    return np.array(mA), np.array(mB), np.array(rows, np.float32)


def _ctx_row(mode, ce, adduct, instr, prec, npk):
    """signals_btml spectrum context (CF row): polarity, CE, adduct code, instrument class, precursor, raw peak count."""
    ad_code = {a: i for i, a in enumerate(BTML_ADDUCTS)}
    md = 1.0 if float(mode) > 0 else -1.0
    a = ad_code.get(adduct, None)
    a = float(len(BTML_ADDUCTS)) if a is None else float(a)
    return np.array([md, float(ce), a, float(instr), float(prec), float(npk)], np.float64)


def _peaks_bt(spec, hshift=BT_HSHIFT):
    """Per-spectrum (mm, deltas, prec, chance rate) list of signals_bt / signals_btml (spectra with >= 2 peaks)."""
    out = []
    for si, s in enumerate(spec):
        mm, ww = prep_peaks(s[0], s[1], s[3])
        if len(mm) >= 2:
            prec = s[3]
            d = np.array(ion_deltas(s[2]), np.float64)
            span = max(prec - 30.0, 50.0)
            p1 = min(0.5, len(mm) * 2 * TOL_DA * (2 * hshift + 1) * len(d) / span)
            out.append((si, mm, d, prec, 1 - (1 - p1) ** 2))
    return out


# =====================================================================================================================
# NP-likeness (RDKit Contrib npscorer.scoreMolWConfidence, verbatim scoring; np_rdkit.py catches errors -> NaN)
# =====================================================================================================================
NP_LICENSE = """NP_Score (RDKit Contrib, Peter Ertl; publicnp.model.gz)
Copyright (c) 2015, Novartis Institutes for BioMedical Research Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:
    * Redistributions of source code must retain the above copyright notice, this list of conditions and the following
      disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
      following disclaimer in the documentation and/or other materials provided with the distribution.
    * Neither the name of Novartis Institutes for BioMedical Research Inc. nor the names of its contributors may be
      used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


def np_score(smiles, fscore, _gen={}):
    """NP-likeness of one SMILES (NaN if it does not parse or the scorer raises), as np_rdkit.py."""
    Chem = _Chem()
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return np.nan
    try:
        if 'g' not in _gen:
            from rdkit.Chem import rdFingerprintGenerator
            _gen['g'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fp = _gen['g'].GetSparseCountFingerprint(m)
        bits = fp.GetNonzeroElements()
        score = 0.0
        bits_found = 0
        for bit in bits:
            if bit in fscore:
                bits_found += 1
                score += fscore[bit]
        score /= float(m.GetNumAtoms())
        confidence = float(bits_found / len(bits))  # noqa: F841  (raises on an empty fingerprint, as npscorer)
        if score > 4:
            score = 4. + math.log10(score - 4. + 1.)
        elif score < -4:
            score = -4. - math.log10(-4. - score + 1.)
        return score
    except Exception:
        return np.nan


# =====================================================================================================================
# K01 library
# =====================================================================================================================
NBITS = 2048
NW = NBITS // 64
WIN = 200.0
TOPN = 10
TAN_MIN = 0.2
PER_STRUCT = 3
ISO_DA = 0.01
TOL, PPM, FLOOR, TOPK, POWER, ENTW = 0.01, 20.0, 0.002, 256, 1.0, True


def _fp_chunk(smiles):
    """signals_knn._fp_chunk: packed Morgan r2 2048-bit fingerprints (little-endian bits, uint64 words)."""
    from rdkit import DataStructs, RDLogger
    Chem = _Chem()
    RDLogger.DisableLog('rdApp.*')
    if 'morgan2048' not in _RD:
        from rdkit.Chem import rdFingerprintGenerator
        _RD['morgan2048'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    gen = _RD['morgan2048']
    out = np.zeros((len(smiles), NW), np.uint64)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        arr = np.zeros(NBITS, np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), arr)
        out[i] = np.packbits(arr, bitorder='little').view(np.uint64)
        ok[i] = True
    return out, ok


def _mp_context(name=None):
    import multiprocessing as mp
    return mp.get_context(name or os.environ.get('ISOLAYER_MP_CONTEXT', 'spawn'))


def fingerprints(smiles, workers=1, mp_context=None):
    smiles = list(smiles)
    if workers <= 1 or len(smiles) < 2000:
        return _fp_chunk(smiles)
    parts = np.array_split(np.asarray(smiles, dtype=object), max(1, 8 * workers))
    with _mp_context(mp_context).Pool(workers) as pool:
        res = pool.map(_fp_chunk, [list(p) for p in parts])
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def rep_spectra(spec_meta_parquet):
    """signals_knn.rep_spectra: up to 3 spectra per (sid, polarity), [M+H]+ / [M-H]- first, then most clean peaks."""
    m = pd.read_parquet(spec_meta_parquet, columns=['sid', 'mode', 'lib', 'adduct', 'n_clean'])
    m['row'] = np.arange(len(m), dtype=np.int64)
    m = m[(m.sid >= 0) & (m.n_clean >= 3)].copy()
    m['pri'] = (~m.adduct.isin(['[M+H]+', '[M-H]-'])).astype(np.int8)
    m = m.sort_values(['sid', 'mode', 'pri', 'n_clean'], ascending=[True, True, True, False])
    m = m.groupby(['sid', 'mode'], sort=False).head(PER_STRUCT)
    m = m.sort_values(['sid', 'mode', 'pri', 'n_clean'], ascending=[True, True, True, False]).reset_index(drop=True)
    return m[['sid', 'mode', 'lib', 'row']]


def _sha1_arrays(*arrs):
    h = hashlib.sha1()
    for a in arrs:
        a = np.asarray(a)
        if a.dtype == object:
            h.update('\x1f'.join(map(str, a.tolist())).encode('utf-8'))
        else:
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(b'|')
    return h.hexdigest()


class K01Library:
    """Structure library of the K01 signals (file-backed arrays so worker processes memory-map them)."""

    def __init__(self, files, sid_of_key, train_sid_of_key, library_dir):
        self.files = dict(files)
        self.sid_of_key = sid_of_key            # inchikey14 -> first sid in mass order (signals_knn sid_of_key)
        self.train_sid_of_key = train_sid_of_key  # structs score key -> first sid in file order (pool train_sid)
        self.library_dir = str(library_dir)
        self._arr = None

    def arrays(self, mmap=True):
        if self._arr is None:
            self._arr = _open_library_arrays(self.files, mmap)
        return self._arr


def _open_library_arrays(files, mmap=True):
    mode = 'r' if mmap else None
    a = {k: np.asarray(np.load(p, mmap_mode=mode)) for k, p in files.items()}
    return a


def prepare_library(library_dir, structs_parquet, cache_dir=None, workers=1, log=None, mp_context=None):
    """Builds or loads (cache_dir) the K01 library: Morgan fingerprints of the train structures sorted by mass
    (mergesort, as signals_knn.library), popcounts, the representative library spectra and the key -> sid maps.
    library_dir holds spec_off.npy, spec_mz.npy, spec_it.npy and spec_meta.parquet (casmi.build.build_spec_cache)."""
    log = log or (lambda *a: None)
    t0 = time.time()
    library_dir = Path(library_dir)
    import pyarrow.parquet as pq
    names = pq.ParquetFile(structs_parquet).schema_arrow.names
    keycol = 'inchikey14' if 'inchikey14' in names else 'key'
    want = ['sid', keycol, 'smiles', 'mass'] + (['key'] if 'key' in names and keycol != 'key' else [])
    ts = pd.read_parquet(structs_parquet, columns=want)
    sig = _sha1_arrays(ts.sid.values, ts.mass.values, ts[keycol].values.astype(object), ts.smiles.values.astype(object))
    cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / 'isolayer_k01'
    sub = cache_dir / f'lib_{sig[:16]}'
    files = {k: str(sub / f'{k}.npy') for k in ('fp', 'pop', 'sid', 'mass', 'key')}
    if not (sub / 'done.json').exists():
        sub.mkdir(parents=True, exist_ok=True)
        fp, ok = fingerprints(ts.smiles.values, workers, mp_context)
        o = np.argsort(ts.mass.values, kind='mergesort')
        o = o[ok[o] & np.isfinite(ts.mass.values[o])]
        keys_o = ts[keycol].to_numpy(dtype=object)[o]
        arr = dict(fp=np.ascontiguousarray(fp[o]), sid=ts.sid.to_numpy()[o].astype(np.int64),
                   mass=ts.mass.to_numpy()[o].astype(np.float64),
                   key=np.array([str(x) for x in keys_o], dtype=f'<U{max([len(str(x)) for x in keys_o] + [1])}'))
        arr['pop'] = np.bitwise_count(arr['fp']).sum(1).astype(np.float64)
        for k, v in arr.items():
            np.save(files[k], v, allow_pickle=False)
        json.dump(dict(structs=str(structs_parquet), n=int(len(o)), n_structs=int(len(ts)), sha1=sig,
                       seconds=round(time.time() - t0, 1)), open(sub / 'done.json', 'w'), indent=1)
        log(f'[signals] K01 library fingerprints {len(o)} ({time.time() - t0:.0f}s) -> {sub}')
    key = np.load(files['key'])
    sid = np.load(files['sid'])
    s = pd.Series(sid, index=key)
    sid_of_key = s[~s.index.duplicated()]
    train_sid_of_key = None
    if 'key' in ts.columns:
        train_sid_of_key = ts.drop_duplicates('key').set_index('key').sid.astype(np.int64)
    elif keycol == 'key':
        train_sid_of_key = ts.drop_duplicates('key').set_index('key').sid.astype(np.int64)
    meta = library_dir / 'spec_meta.parquet'
    st = os.stat(meta)
    rsub = sub / f'rep_{st.st_size}_{int(st.st_mtime)}'
    rfiles = {k: str(rsub / f'{k}.npy') for k in ('rmode', 'rlib', 'rrow', 'starts')}
    if not (rsub / 'done.json').exists():
        rsub.mkdir(parents=True, exist_ok=True)
        rep = rep_spectra(meta)
        rs = rep.sid.values
        starts = np.searchsorted(rs, np.arange(int(max(sid.max(), rs.max())) + 2))
        np.save(rfiles['rmode'], rep['mode'].values.astype(np.int64))
        np.save(rfiles['rlib'], rep.lib.values.astype(np.int64))
        np.save(rfiles['rrow'], rep.row.values.astype(np.int64))
        np.save(rfiles['starts'], starts.astype(np.int64))
        json.dump(dict(n_rep=int(len(rep)), n_struct=int(rep.sid.nunique())), open(rsub / 'done.json', 'w'))
        log(f'[signals] K01 representative spectra {len(rep)} for {rep.sid.nunique()} structures')
    files = {k: v for k, v in files.items() if k != 'key'}
    files.update(rfiles)
    files.update(off=str(library_dir / 'spec_off.npy'), mz=str(library_dir / 'spec_mz.npy'),
                 it=str(library_dir / 'spec_it.npy'))
    log(f'[signals] K01 library ready ({time.time() - t0:.0f}s)')
    return K01Library(files, sid_of_key, train_sid_of_key, library_dir)


# =====================================================================================================================
# state
# =====================================================================================================================
class SignalState:
    def __init__(self, path, manifest, bt, btml_truth, btml_decoy, np_model):
        self.path = str(path)
        self.manifest = manifest
        self.bt = bt
        self.btml_truth = btml_truth
        self.btml_decoy = btml_decoy
        self.np_model = np_model


def _open_state(path, name, mode):
    """Opens a state file written gzipped (name ends in .gz). Also accepts the file already decompressed, under the
    same name or without the .gz suffix, in case a dataset upload service extracted it."""
    kw = {'encoding': 'utf-8'} if 't' in mode else {}
    p = path / name
    if p.is_file():
        with open(p, 'rb') as fh:
            is_gz = fh.read(2) == b'\x1f\x8b'
        return gzip.open(p, mode, **kw) if is_gz else open(p, mode, **kw)
    q = path / name[:-3] if name.endswith('.gz') else None
    if q is not None and q.is_file():
        return open(q, mode, **kw)
    raise FileNotFoundError(str(p))


def load_state(path):
    """Loads a state directory written by fit_state (bt rate table, btml LightGBM models, NP model)."""
    import lightgbm as lgb
    path = Path(path)
    man = json.load(open(path / 'manifest.json'))
    if int(man.get('format_version', -1)) != FORMAT_VERSION:
        raise ValueError(f'state format {man.get("format_version")} != {FORMAT_VERSION}')
    r = json.load(open(path / 'bt_rates.json'))
    keys = r['keys']
    bt = dict(idx={k: i for i, k in enumerate(keys)}, unseen=keys.index('<unseen>'),
              lt=np.array(r['lt'], np.float64), lnt=np.array(r['lnt'], np.float64),
              lnb_h=np.array(r['lnb_h'], np.float64), lnb_m=np.array(r['lnb_m'], np.float64))
    with _open_state(path, 'btml_truth.txt.gz', 'rt') as f:
        mt = lgb.Booster(model_str=f.read())
    with _open_state(path, 'btml_decoy.txt.gz', 'rt') as f:
        md = lgb.Booster(model_str=f.read())
    with _open_state(path, 'publicnp.model.gz', 'rb') as f:
        fscore = pickle.load(f)
    return SignalState(path, man, bt, mt, md, fscore)


# =====================================================================================================================
# per-query computation
# =====================================================================================================================
_W = {}


def _worker_init(state, lib_files, lib_grp, numba_threads=1):
    """state: SignalState (in-process use) or a state directory (worker processes load it themselves)."""
    if numba is not None and numba_threads:
        try:
            numba.set_num_threads(int(numba_threads))
        except Exception:
            pass
    _W.clear()
    _W['state'] = state if isinstance(state, SignalState) else (load_state(state) if state else None)
    _W['lib'] = _open_library_arrays(lib_files, True) if lib_files else None
    _W['lib_grp'] = lib_grp
    _W['cache'] = dict(fr={}, f1={}, clv={}, bt={}, np={}, fp={})


def _cached(kind, smi, fn):
    c = _W['cache'][kind]
    if smi in c:
        return c[smi]
    if len(c) > 60000:
        c.clear()
    v = fn(smi)
    c[smi] = v
    return v


def _q_frpub(spec, smiles):
    if not spec:
        return np.full(len(smiles), np.nan)
    sp = [dict(mz=np.asarray(s[0], float), it=np.asarray(s[1], float) / max(np.max(s[1]), 1e-12), adduct=s[2],
               prec=s[3], mode=s[4]) for s in spec if len(s[0])]
    cache = _W['cache']['fr']
    if len(cache) > 30000:
        cache.clear()
    vals = fr_score_molecule(sp, list(smiles), cache=cache)
    return np.array([np.nan if v is None else v for v in vals], np.float64)


def _q_frag1(spec, smiles):
    out = np.full((len(smiles), 2), np.nan)
    peaks = []
    for s in spec:
        m, w = prep_peaks(s[0], s[1], s[3])
        if len(m) >= 2:
            peaks.append((m, np.sqrt(w), np.array(ion_deltas(s[2]), np.float64), s[3]))
    if not peaks:
        return out
    f1c = _W['cache']['f1']
    if len(f1c) > 60000:
        f1c.clear()
    for i, smi in enumerate(smiles):
        f1 = _frag1_of(smi, f1c)
        vp, vl = [], []
        for (m, w, d, prec) in peaks:
            N = len(m)
            span = max(prec - 30.0, 50.0)
            f1r = f1[(f1 > 50) & (f1 < prec - 17)]
            if len(f1r):
                hit = _frag_hits(f1r, m, d, 1, TOL_DA, TOL_PPM)
                prec1 = hit.mean()
                p0 = min(0.5, N * 2 * TOL_DA * 3 / span)
                pt = 0.35
                llr = float(hit.sum() * math.log(pt / p0) + (len(hit) - hit.sum()) * math.log((1 - pt) / (1 - p0)))
                vp.append(prec1); vl.append(llr / max(len(hit), 1))
        out[i, 0] = max(vp) if vp else np.nan
        out[i, 1] = max(vl) if vl else np.nan
    return out


def _q_bt(spec, smiles, bt):
    out = np.full((len(smiles), 2), np.nan)
    peaks = [(mm, d, prec, pp) for (si, mm, d, prec, pp) in _peaks_bt(spec, BT_HSHIFT)]
    if not peaks:
        return out
    idx, unseen = bt['idx'], bt['unseen']
    lt, lnt = bt['lt'], bt['lnt']
    lnb_h, lnb_m = bt['lnb_h'], bt['lnb_m']
    for i, smi in enumerate(smiles):
        cv = _cached('clv', smi, cleavages)
        if cv is None or len(cv[0]) == 0:
            continue
        mA, mB, keys, small_n = cv
        kid = np.array([idx.get(k, unseen) for k in keys], np.int32)
        H = np.zeros((len(peaks), len(kid)), bool)
        V = np.zeros((len(peaks), len(kid)), bool)
        p0 = np.zeros(len(peaks))
        for s, (mm, d, prec, pp) in enumerate(peaks):
            inA = (mA >= 49) & (mA <= prec - 17)
            inB = (mB >= 49) & (mB <= prec - 17)
            hA = _frag_hits(mA, mm, d, BT_HSHIFT, TOL_DA, TOL_PPM) & inA
            hB = _frag_hits(mB, mm, d, BT_HSHIFT, TOL_DA, TOL_PPM) & inB
            H[s] = hA | hB
            V[s] = inA | inB
            p0[s] = pp
        nv = V.sum(1)
        ok = nv > 0
        if not ok.any():
            continue
        llr = ((H * (lt[kid] - np.log(p0)[:, None]) + (~H) * (lnt[kid] - np.log(1 - p0)[:, None])) * V).sum(1)
        nb = ((H * lnb_h[kid] + (~H) * lnb_m[kid]) * V).sum(1)
        out[i, 0] = np.max(llr[ok] / nv[ok])
        out[i, 1] = np.mean(nb[ok])
    return out


def _btml_pairs(spec, smiles, rows=None):
    """Pairs (candidate, spectrum, valid bond) of signals_btml in the bench order: candidate, spectrum, bond.
    Returns (P_c, P_s, X float32, hit) or None."""
    lst = _peaks_bt(spec, 1)
    if not lst:
        return None
    CF = np.vstack([_ctx_row(s[4], s[5], s[2], s[6], s[3], len(s[0])) for s in spec]).astype(np.float32)
    P_c, P_s, X, Hh = [], [], [], []
    for i in (range(len(smiles)) if rows is None else rows):
        tb = _cached('bt', smiles[i], bond_table)
        if tb is None or len(tb[0]) == 0:
            continue
        mA, mB, BFt = tb
        for (si, mm, d, prec, pp) in lst:
            inA = (mA >= 49) & (mA <= prec - 17)
            inB = (mB >= 49) & (mB <= prec - 17)
            v = inA | inB
            if not v.any():
                continue
            h = (_frag_hits(mA, mm, d, 1, TOL_DA, TOL_PPM) & inA) | (_frag_hits(mB, mm, d, 1, TOL_DA, TOL_PPM) & inB)
            nv = int(v.sum())
            P_c.append(np.full(nv, i, np.int64)); P_s.append(np.full(nv, si, np.int64))
            X.append(np.hstack([BFt[v], np.repeat(CF[si:si + 1], nv, axis=0)]))
            Hh.append(h[v])
    if not P_c:
        return None
    return np.concatenate(P_c), np.concatenate(P_s), np.vstack(X), np.concatenate(Hh)


def _q_btml(spec, smiles, mt, md):
    out = np.full(len(smiles), np.nan)
    pr = _btml_pairs(spec, smiles)
    if pr is None:
        return out
    P_c, P_s, X, h = pr
    pt = mt.predict(X, num_threads=1)
    pd_ = md.predict(X, num_threads=1)
    pt = np.clip(pt, 1e-3, 1 - 1e-3); pd_ = np.clip(pd_, 1e-3, 1 - 1e-3)
    nb = np.where(h, np.log(pt / pd_), np.log((1 - pt) / (1 - pd_)))
    nspec = max(len(spec), 1)
    key = P_c * nspec + P_s
    uk, inv = np.unique(key, return_inverse=True)
    s_nb = np.bincount(inv, nb)
    rr = (uk // nspec).astype(np.int64)
    agg = pd.DataFrame({'r': rr, 'nb': s_nb}).groupby('r').agg(nb=('nb', 'mean'))
    out[agg.index.values] = agg.nb.values
    return out


def _q_np(smiles, fscore):
    return np.array([_cached('np', s, lambda x: np_score(x, fscore)) for s in smiles], np.float64)


@njit(cache=_NB_CACHE)
def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=_NB_CACHE)
def _tanimoto_window(L, lpop, f, fpop):
    """tan = inter / max(lpop + fpop - inter, 1) with the same float64 operations as signals_knn (exact integers)."""
    n = L.shape[0]; nw = L.shape[1]
    out = np.empty(n, np.float64)
    for i in range(n):
        c = np.uint64(0)
        for w in range(nw):
            c += _popcount64(L[i, w] & f[w])
        x = np.float64(c)
        t = lpop[i] + fpop - x
        if t < 1.0:
            t = 1.0
        out[i] = x / t
    return out


def _tan_numpy(L, lpop, f):
    inter = np.bitwise_count(L & f).sum(1).astype(np.float64)
    return inter / np.maximum(lpop + float(np.bitwise_count(f).sum()) - inter, 1.0)


def _q_knn(smiles, ksid, tsid, spec, target, target_iso, excl, fast=True):
    """signals_knn._query (kn_w4, kn_max) + run_knn_robust.agg(xiso=True) for one query."""
    n = len(smiles)
    out = np.full((n, 3), np.nan)
    qspec = _query_spec(spec)
    if not qspec:
        return out, []
    A = _W['lib']
    lib_mass, lib_fp, lib_pop, lib_sid = A['mass'], A['fp'], A['pop'], A['sid']
    rmode, rlib, rrow, starts = A['rmode'], A['rlib'], A['rrow'], A['starts']
    off, mz, it = A['off'], A['mz'], A['it']
    a = np.searchsorted(lib_mass, target - WIN, 'left'); b = np.searchsorted(lib_mass, target + WIN, 'right')
    L = lib_fp[a:b]
    lpop = lib_pop[a:b]
    lsid = lib_sid[a:b]; lmass = lib_mass[a:b]
    if excl is not None and _W.get('lib_grp') is not None:
        grp, s1, qlib = excl
        in_grp = _W['lib_grp'][a:b] == grp
    else:
        s1, qlib = False, -1
        in_grp = np.zeros(len(lsid), bool)
    drop_struct = in_grp if not s1 else np.zeros(len(lsid), bool)
    fps, okf = [], []
    for s in smiles:
        v = _cached('fp', s, lambda x: _fp_chunk([x]))
        fps.append(v[0][0]); okf.append(bool(v[1][0]))
    nb_list = [None] * n
    for k in range(n):
        if not okf[k]:
            continue
        f = fps[k]
        if fast and HAVE_NUMBA:
            tan = _tanimoto_window(L, lpop, f, float(np.bitwise_count(f).sum()))
        else:
            tan = _tan_numpy(L, lpop, f)
        tan[drop_struct] = -1.0
        tan[(lsid == ksid[k]) | (lsid == tsid[k])] = -1.0
        n_take = min(TOPN + 5, len(tan))
        if n_take == 0:
            nb_list[k] = (np.zeros(0, np.int64), np.zeros(0))
            continue
        top = np.argpartition(-tan, n_take - 1)[:n_take]
        top = top[np.argsort(-tan[top], kind='mergesort')]
        top = top[tan[top] >= TAN_MIN][:TOPN]
        nb_list[k] = (top, tan[top])
    done = [x[0] for x in nb_list if x is not None]
    uniq = np.unique(np.concatenate(done)) if done else np.zeros(0, np.int64)
    s_of = {}
    for j in uniq:
        sid = int(lsid[j])
        r0, r1 = starts[sid], starts[sid + 1]
        best = 0.0
        for md, (qm, qp) in qspec.items():
            sel = np.arange(r0, r1)[rmode[r0:r1] == md]
            if s1 and in_grp[j]:
                sel = sel[rlib[sel] != qlib]
            if len(sel) == 0:
                continue
            cand = rrow[sel]
            shift = np.full(len(cand), target - float(lmass[j]))
            sc = search_shift(qm, qp, cand, shift, off, mz, it, TOL, PPM, FLOOR, TOPK, POWER, ENTW)
            if len(sc):
                best = max(best, float(sc.max()))
        s_of[int(j)] = best
    det = []
    for k in range(n):
        if nb_list[k] is None:
            continue
        top, tn = nb_list[k]
        if len(top) == 0:
            continue
        s = np.array([s_of[int(j)] for j in top])
        w = tn ** 4
        out[k, 0] = (w * s).sum() / w.sum()
        out[k, 1] = (tn * s).max()
        for r, (j, t_, s_) in enumerate(zip(top, tn, s)):
            det.append((k, r, int(lsid[j]), float(t_), float(s_), float(lmass[j])))
    if det:
        D = pd.DataFrame(det, columns=['k', 'rank', 'sid', 'tan', 's', 'mass'])
        iso = np.abs(D['mass'].values - target_iso) < ISO_DA
        d = D[~iso]
        if len(d):
            w = d.tan.values ** 4
            g = pd.DataFrame({'k': d.k.values, 'ws': w * d.s.values, 'w': w})
            agg = g.groupby('k')[['ws', 'w']].sum()
            v = agg.ws / agg.w.where(agg.w > 0)
            out[v.index.values, 2] = v.values
    return out, det


def _query_spec(spec):
    """signals_knn.query_spectra for one query: merged spectrum per polarity -> (qm, qp)."""
    out = {}
    by_mode = {}
    for s in spec:
        by_mode.setdefault(s[4], []).append(s)
    for md in sorted(by_mode):
        g = by_mode[md]
        mode = 1 if str(md).startswith(('p', '+', '1')) else -1
        mm, ii = merge_spectra([(np.asarray(x[0], np.float64), np.asarray(x[1], np.float64)) for x in g])
        qm, qp = prep_query(np.asarray(mm, np.float64), np.asarray(ii, np.float64), FLOOR, TOPK, POWER, ENTW)
        if len(qm):
            out[mode] = (qm, qp)
    return out


def _run_query(task):
    """All requested columns for one query. task keys: pos, smiles, ksid, tsid, spec, target, target_iso, excl, cols."""
    cols = task['cols']
    smiles = task['smiles']; spec = task['spec']
    n = len(smiles)
    res = {}
    st = _W['state']
    if 'fr_pub' in cols:
        res['fr_pub'] = _q_frpub(spec, smiles)
    if 'np_likeness' in cols:
        res['np_likeness'] = _q_np(smiles, st.np_model)
    if 'bt_llr' in cols or 'bt_nb' in cols:
        v = _q_bt(spec, smiles, st.bt)
        res['bt_llr'], res['bt_nb'] = v[:, 0], v[:, 1]
    if 'btml_nb' in cols:
        res['btml_nb'] = _q_btml(spec, smiles, st.btml_truth, st.btml_decoy)
    if 'fr_llr' in cols or 'fr_prec1' in cols:
        v = _q_frag1(spec, smiles)
        res['fr_prec1'], res['fr_llr'] = v[:, 0], v[:, 1]
    det = []
    if any(c in cols for c in KNN_COLS):
        if task['target'] is not None and np.isfinite(task['target']):
            v, det = _q_knn(smiles, task['ksid'], task['tsid'], spec, task['target'], task['target_iso'],
                            task['excl'], task.get('fast', True))
        else:
            v = np.full((n, 3), np.nan)
        res['kn_w4'], res['kn_max'], res['kx_xiso'] = v[:, 0], v[:, 1], v[:, 2]
    out = np.column_stack([res[c] for c in cols]) if cols else np.zeros((n, 0))
    return task['pos'], out, (task['qid'], det) if task.get('detail') else None


def _mode_int(md):
    if isinstance(md, str):
        return 1 if md.strip().lower().startswith(('p', '+', '1')) else -1
    return int(md)


def _spec_tuples(g):
    """Per-spectrum tuples (mz, it, adduct, prec, mode, ce, instr) in the input row order."""
    ce = g['ce'].astype(float).values if 'ce' in g else np.full(len(g), np.nan)
    ins = g['instr'].values if 'instr' in g else np.full(len(g), 5)
    return [(m, i, str(a), float(p), _mode_int(md), float(c), ins_) for m, i, a, p, md, c, ins_ in
            zip(g.mz.values, g.it.values, g.adduct.values, g.prec.values, g['mode'].values, ce, ins)]


def compute(cands, spectra, queries, state, library_dir=None, structs_parquet=None, workers=1, exclusions=None,
            columns=None, cache_dir=None, library=None, log=None, fast_tanimoto=True, mp_context=None,
            return_detail=False):
    """The COLUMNS signals for every candidate row (DataFrame aligned with cands.index, NaN where not computable).

    queries       None or DataFrame qid, target (NaN / missing -> query_targets(); see the module docstring)
    state         SignalState (load_state) or a state directory path
    library_dir   directory with spec_off.npy / spec_mz.npy / spec_it.npy / spec_meta.parquet (K01 only)
    structs_parquet  train structures parquet (sid, inchikey14 or key, smiles, mass[, key]) (K01 only)
    workers       worker processes (<= 1: in-process)
    exclusions    bench simulation only: dict(lib_grp=Series sid -> identity group, queries=DataFrame indexed by qid
                  with grp, scenario ('S1' / 'S2'), qlib). S2 drops the query group's library structures, S1 drops
                  that group's spectra in the query library (signals_knn). None at deployment.
    library       a K01Library from prepare_library (reuse across calls); built from library_dir/structs otherwise
    """
    log = log or (lambda *a: None)
    t0 = time.time()
    cols = list(COLUMNS if columns is None else columns)
    bad = [c for c in cols if c not in COLUMNS]
    if bad:
        raise KeyError(f'unknown columns {bad}')
    if isinstance(state, (str, Path)):
        state = load_state(state)
    need_knn = any(c in cols for c in KNN_COLS)
    lib = library
    if need_knn and lib is None:
        lib = prepare_library(library_dir, structs_parquet, cache_dir=cache_dir, workers=workers, log=log,
                              mp_context=mp_context)
    n = len(cands)
    out = np.full((n, len(cols)), np.nan)
    if n == 0:
        return pd.DataFrame(out, index=cands.index, columns=cols)
    qid_arr = cands['qid'].to_numpy()
    smiles_arr = cands['smiles'].to_numpy(dtype=object)
    keys = cands['key'].astype(object).to_numpy() if 'key' in cands else np.full(n, None, dtype=object)
    if 'train_sid' in cands:
        tsid = pd.to_numeric(cands['train_sid'], errors='coerce').fillna(-1).astype(np.int64).to_numpy()
    elif lib is not None and lib.train_sid_of_key is not None:
        tsid = lib.train_sid_of_key.reindex(keys).fillna(-1).astype(np.int64).to_numpy()
    else:
        tsid = np.full(n, -1, np.int64)
    if lib is not None:
        ksid = lib.sid_of_key.reindex(keys).fillna(-1).astype(np.int64).to_numpy()
    else:
        ksid = np.full(n, -1, np.int64)
    spec_by_q = {k: _spec_tuples(g) for k, g in spectra.groupby('qid', sort=False)}
    if queries is not None and 'target' in queries:
        qt = queries.drop_duplicates('qid').set_index('qid')['target'].astype(float)
    else:
        qt = pd.Series(dtype=float)
    lib_grp = None
    exq = None
    if exclusions is not None:
        exq = exclusions['queries']
        if lib is not None:
            sid_l = np.load(lib.files['sid'])
            lib_grp = exclusions['lib_grp'].reindex(sid_l).fillna(-1).astype(np.int64).to_numpy()
    tasks = []
    for qid, pos in pd.Series(np.arange(n)).groupby(qid_arr, sort=False):
        pos = pos.values
        spec = spec_by_q.get(qid, [])
        target = float(qt.get(qid, np.nan))
        if not np.isfinite(target) and spec:
            target = float(np.nanmedian(neutral_mass([s[3] for s in spec], [s[2] for s in spec])))
        target_iso = target
        excl = None
        if exq is not None and qid in exq.index:
            e = exq.loc[qid]
            excl = (int(e['grp']), str(e['scenario']) == 'S1', int(e['qlib']))
        tasks.append(dict(qid=qid, pos=pos, smiles=list(smiles_arr[pos]), ksid=ksid[pos], tsid=tsid[pos], spec=spec,
                          target=target, target_iso=target_iso, excl=excl, cols=tuple(cols), fast=fast_tanimoto,
                          detail=return_detail))
    lib_files = lib.files if (lib is not None and need_knn) else None
    if need_knn:
        warmup_kernels()   # one compile / cache entry for all processes of this run (see DEFINITION_NOTES)
    details = []
    if workers <= 1:
        saved = dict(_W)
        _worker_init(state, lib_files, lib_grp, numba_threads=0)
        try:
            for t in tasks:
                pos, v, det = _run_query(t)
                out[pos] = v
                if det:
                    details.append(det)
        finally:
            _W.clear(); _W.update(saved)
    else:
        ctx = _mp_context(mp_context)
        order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i]['pos']))  # big queries first
        with ctx.Pool(workers, initializer=_worker_init, initargs=(state.path, lib_files, lib_grp, 1)) as pool:
            for k, (pos, v, det) in enumerate(pool.imap_unordered(_run_query, [tasks[i] for i in order], chunksize=1)):
                out[pos] = v
                if det:
                    details.append(det)
                if (k + 1) % 200 == 0:
                    log(f'[signals] {k + 1}/{len(tasks)} queries ({time.time() - t0:.0f}s)')
    df = pd.DataFrame(out, index=cands.index, columns=cols)
    log(f'[signals] {n} candidates, {len(tasks)} queries ({time.time() - t0:.0f}s)')
    if return_detail:
        return df, details
    return df


def spectra_from_competition(df, qid_col='molecule_id', adducts=tuple(TEST_ADDUCTS), max_per_query=16):
    """Bench-format spectra from competition rows (ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct,
    ionization_mode, instrument_type, collision_energy_ev): peaks cleaned like casmi.build.build_spec_cache
    (<= precursor + 2 Da, floor 0.1 % of base peak, top 512, sorted by m/z, base peak 1, float32), mode +1/-1,
    instr = casmi.build.instr_family, ce = mean collision energy (NaN if missing).
    Selection as the bench queries (kaggle_build_px pick_rows): only casmi.chem.TEST_ADDUCTS and at most 16 spectra
    per query, here the first 16 in input order (the bench drew a random 16 when a query had more); None disables."""
    rows = []
    n_of = {}
    for r in df.itertuples(index=False):
        if adducts is not None and str(getattr(r, 'adduct')) not in adducts:
            continue
        q_ = getattr(r, qid_col)
        if max_per_query is not None and n_of.get(q_, 0) >= max_per_query:
            continue
        n_of[q_] = n_of.get(q_, 0) + 1
        mz = np.asarray(getattr(r, 'ms2_mzs'), np.float64)
        it = np.asarray(getattr(r, 'ms2_normalized_intensities'), np.float64)
        prec = float(getattr(r, 'precursor_mz'))
        m2, i2 = clean_peaks(mz, it, prec, 0.001, 512, 2.0)
        ce = getattr(r, 'collision_energy_ev', None)
        ce_l = [] if ce is None or (isinstance(ce, float) and np.isnan(ce)) else list(np.atleast_1d(ce))
        rows.append(dict(qid=getattr(r, qid_col), adduct=str(getattr(r, 'adduct')),
                         mode=1 if str(getattr(r, 'ionization_mode')) == 'positive' else -1, prec=prec,
                         ce=float(np.mean(ce_l)) if len(ce_l) else np.nan, ce_n=len(ce_l),
                         instr=instr_family(getattr(r, 'instrument_type', None)),
                         mz=m2.astype(np.float64), it=i2.astype(np.float64)))
    return pd.DataFrame(rows)


def query_targets(spectra):
    """The bench query target: nanmedian of casmi.chem.neutral_mass(prec, adduct) over each query's spectra
    (DataFrame qid, target; what compute() uses when queries is None or a target is NaN)."""
    nm = neutral_mass(spectra['prec'].to_numpy(np.float64), spectra['adduct'].astype(str).to_numpy())
    t = pd.Series(nm).groupby(spectra['qid'].to_numpy(), sort=False).agg(lambda x: float(np.nanmedian(x.values)))
    return pd.DataFrame({'qid': t.index, 'target': t.values})


def instr_family(s):
    """casmi.build.instr_family."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 5
    t = str(s).lower()
    if 'timstof' in t: return 0  # noqa: E701
    if 'orbitrap' in t or 'qft' in t or 'ftms' in t or 'hybrid ft' in t or 'itft' in t or 'exactive' in t or \
            'ft-icr' in t or 'fticr' in t: return 1  # noqa: E701
    if 'tof' in t: return 2  # noqa: E701
    if 'trap' in t or 'qit' in t or 'lit' in t: return 3  # noqa: E701
    if 'qq' in t or 'quattro' in t or 'triple' in t: return 4  # noqa: E701
    return 5


# =====================================================================================================================
# fitting (bench-side only: reads experiments/sigbench_20261202 files, never imports its modules)
# =====================================================================================================================
def _load_bench(bench_dir):
    bench_dir = Path(bench_dir)
    q = pd.read_parquet(bench_dir / 'data' / 'bench' / 'queries.parquet')
    c = pd.read_parquet(bench_dir / 'data' / 'bench' / 'cands.parquet',
                        columns=['qid', 'pid', 'key', 'formula', 'smiles', 'cmass', 'train_sid', 'is_truth'])
    c = c.sort_values(['qid', 'pid'], kind='mergesort').reset_index(drop=True)   # bench.load
    spectra = pd.read_parquet(bench_dir / 'data' / 'bench' / 'spectra.parquet')
    return q, c, spectra


def _topk_mask(c, base, k):
    r = pd.Series(base).groupby(c.qid.values).rank(ascending=False, method='first').values
    return r <= k


def _iso_mask(q, c):
    tf = c[c.is_truth].groupby('qid').formula.first()
    same = (c.formula.values == tf.reindex(c.qid).values)
    scen = q.set_index('qid').scenario.reindex(c.qid).values
    m = same & (scen == 'S2')
    nn = pd.Series(m).groupby(c.qid.values).transform('sum').values
    return m & (nn >= 2)


def bench_signal_rows(bench_dir, k=30):
    """(q, c, spectra, sig_mask, iso_mask) of run_wave1: c_sig = top-k of cache/base.npy | ISO rows."""
    bench_dir = Path(bench_dir)
    q, c, spectra = _load_bench(bench_dir)
    base = np.load(bench_dir / 'cache' / 'base.npy')
    mt = _topk_mask(c, base, k)
    mi = _iso_mask(q, c)
    sig = mt | mi
    stored = bench_dir / 'data' / 'signals' / 'frag.parquet'
    if stored.exists():
        idx = pd.read_parquet(stored, columns=['fr_pub']).index
        if not idx.equals(c.index[sig]):
            raise RuntimeError('recomputed signal rows differ from data/signals/frag.parquet')
    return q, c, spectra, sig, mi


def _map_chunks(fn, items, workers, mp_context=None, per=8):
    items = list(items)
    if workers <= 1 or len(items) < 500:
        return fn(items)
    parts = np.array_split(np.asarray(items, dtype=object), max(1, workers * per))
    with _mp_context(mp_context).Pool(workers) as pool:
        res = pool.map(fn, [list(p) for p in parts])
    return [x for r in res for x in r]


def _clv_chunk(smiles):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [cleavages(s) for s in smiles]


def _bt_chunk(smiles):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [bond_table(s) for s in smiles]


def _fit_bt(q, c_sig, spectra, iso_rows, folds, workers, log):
    """signals_bt.compute rate tables (hshift 1, 20 pseudo-counts) for each fold in `folds` ('P' = all F)."""
    t0 = time.time()
    uniq = pd.unique(c_sig.smiles.values)
    clv = _map_chunks(_clv_chunk, uniq, workers)
    cmap = dict(zip(uniq, clv))
    log(f'  bt cleavages: {len(uniq)} structures ({time.time() - t0:.0f}s)')
    qi = q.set_index('qid')
    qids = c_sig.qid.values
    panel = qi.panel.reindex(qids).values
    fold = qi.grp_fold.reindex(qids).values
    scen = qi.scenario.reindex(qids).values
    truth = c_sig.is_truth.values.astype(bool)
    train_base = (panel != 'P') & (scen == 'S2')
    need = train_base & (truth | iso_rows)
    key_id = {}
    spec_by_q = {k: v for k, v in spectra.groupby('qid')}
    recs = [None] * len(c_sig)
    pos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    for qid, g in c_sig.groupby('qid', sort=False):
        sp = spec_by_q.get(qid)
        if sp is None:
            continue
        peaks = []
        for mz, it, prec, ad in zip(sp.mz, sp.it, sp.prec, sp.adduct):
            mm, ww = prep_peaks(mz, it, prec)
            if len(mm) >= 2:
                d = np.array(ion_deltas(ad), np.float64)
                span = max(prec - 30.0, 50.0)
                p1 = min(0.5, len(mm) * 2 * TOL_DA * (2 * BT_HSHIFT + 1) * len(d) / span)
                peaks.append((mm, d, prec, 1 - (1 - p1) ** 2))
        if not peaks:
            continue
        for ridx, smi in zip(pos.reindex(g.index).values, g.smiles.values):
            cv = cmap.get(smi)
            if cv is None or len(cv[0]) == 0:
                continue
            mA, mB, keys, small_n = cv
            kid = np.array([key_id.setdefault(k, len(key_id)) for k in keys], np.int32)
            if not need[ridx]:
                continue
            H = np.zeros((len(peaks), len(kid)), bool)
            V = np.zeros((len(peaks), len(kid)), bool)
            for s, (mm, d, prec, pp) in enumerate(peaks):
                inA = (mA >= 49) & (mA <= prec - 17)
                inB = (mB >= 49) & (mB <= prec - 17)
                hA = _frag_hits(mA, mm, d, BT_HSHIFT, TOL_DA, TOL_PPM) & inA
                hB = _frag_hits(mB, mm, d, BT_HSHIFT, TOL_DA, TOL_PPM) & inB
                H[s] = hA | hB
                V[s] = inA | inB
            recs[ridx] = (kid, H, V)
    nk = len(key_id)
    keys_ordered = [None] * nk
    for k_, i_ in key_id.items():
        keys_ordered[i_] = k_
    log(f'  bt hits computed ({time.time() - t0:.0f}s): {nk} bond types, {sum(r is not None for r in recs)} rows')

    def rates(mask):
        ht = np.zeros(nk); nt = np.zeros(nk); hd = np.zeros(nk); nd = np.zeros(nk)
        for r in np.flatnonzero(mask):
            rec = recs[r]
            if rec is None:
                continue
            kid, H, V = rec[0], rec[1], rec[2]
            hs = (H & V).sum(0); ns = V.sum(0)
            if truth[r]:
                np.add.at(ht, kid, hs); np.add.at(nt, kid, ns)
            elif iso_rows[r]:
                np.add.at(hd, kid, hs); np.add.at(nd, kid, ns)
        gt = ht.sum() / max(nt.sum(), 1); gd = hd.sum() / max(nd.sum(), 1)
        pt = (ht + 20 * gt) / (nt + 20); pdd = (hd + 20 * gd) / (nd + 20)
        return np.clip(pt, 1e-3, 1 - 1e-3), np.clip(pdd, 1e-3, 1 - 1e-3), gt, gd, (ht, nt, hd, nd)

    res = {}
    for k in folds:
        tr = train_base if k == 'P' else train_base & (fold != k)
        pt, pdd, gt, gd, cnt = rates(tr)
        lt, lnt = np.log(pt), np.log(1 - pt)
        lnb_h = np.log(pt / pdd); lnb_m = np.log((1 - pt) / (1 - pdd))
        # unseen bond type = zero counts (the bench gives such keys the clipped global rates)
        z = np.zeros(1)
        pt_u = np.clip((z + 20 * gt) / (z + 20), 1e-3, 1 - 1e-3)
        pd_u = np.clip((z + 20 * gd) / (z + 20), 1e-3, 1 - 1e-3)
        u = [np.log(pt_u)[0], np.log(1 - pt_u)[0], np.log(pt_u / pd_u)[0], np.log((1 - pt_u) / (1 - pd_u))[0]]
        zero = np.flatnonzero((cnt[1] == 0) & (cnt[3] == 0))
        if len(zero):
            assert lt[zero[0]] == u[0] and lnb_h[zero[0]] == u[2], 'unseen-key rates differ from zero-count keys'
        res[k] = dict(keys=keys_ordered + ['<unseen>'], lt=lt.tolist() + [u[0]], lnt=lnt.tolist() + [u[1]],
                      lnb_h=lnb_h.tolist() + [u[2]], lnb_m=lnb_m.tolist() + [u[3]],
                      ht=cnt[0].tolist() + [0.0], nt=cnt[1].tolist() + [0.0], hd=cnt[2].tolist() + [0.0],
                      nd=cnt[3].tolist() + [0.0], gt=float(gt), gd=float(gd), pseudo=20, hshift=BT_HSHIFT,
                      n_train_rows=int((tr & (truth | iso_rows)).sum()))
        log(f'  bt fold {k}: global truth rate {gt:.3f}, decoy rate {gd:.3f} ({time.time() - t0:.0f}s)')
    return res


def _lgb_btml(X, y, seed=0, rounds=300, threads=6):
    import lightgbm as lgb
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  seed=seed, num_threads=threads)
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)


def _fit_btml(q, c_sig, spectra, iso_rows, folds, workers, log, seed=0, decoys_per_query=4, threads=6):
    """signals_btml.compute training: truth model and decoy-subsample model for each fold in `folds`."""
    t0 = time.time()
    qi = q.set_index('qid')
    qids = c_sig.qid.values
    panel = qi.panel.reindex(qids).values
    fold = qi.grp_fold.reindex(qids).values
    scen = qi.scenario.reindex(qids).values
    truth = c_sig.is_truth.values.astype(bool)
    train_base = (panel != 'P') & (scen == 'S2')
    rng = np.random.default_rng(seed)
    dec = np.zeros(len(c_sig), bool)
    cand = np.flatnonzero(train_base & iso_rows & ~truth)
    if len(cand):
        dq = pd.Series(cand).groupby(qids[cand]).apply(
            lambda s: s.sample(min(decoys_per_query, len(s)), random_state=int(rng.integers(1 << 30))).values)
        dec[np.concatenate(dq.values)] = True
    need = train_base & (truth | dec)
    spectra = spectra.reset_index(drop=True)
    spec_rows = {k: v.index.values for k, v in spectra.groupby('qid')}
    ad_code = {a: i for i, a in enumerate(BTML_ADDUCTS)}
    CF = np.column_stack([np.where(spectra['mode'].astype(float).values > 0, 1.0, -1.0),
                          spectra.ce.astype(float).values,
                          spectra.adduct.map(ad_code).fillna(len(BTML_ADDUCTS)).astype(float).values,
                          spectra.instr.astype(float).values,
                          spectra.prec.astype(float).values,
                          np.array([len(x) for x in spectra.mz], float)]).astype(np.float32)
    peaks = {}
    for qid, ii in spec_rows.items():
        lst = []
        for r in ii:
            mm, ww = prep_peaks(spectra.mz.iat[r], spectra.it.iat[r], spectra.prec.iat[r])
            if len(mm) >= 2:
                prec = float(spectra.prec.iat[r])
                d = np.array(ion_deltas(spectra.adduct.iat[r]), np.float64)
                span = max(prec - 30.0, 50.0)
                p1 = min(0.5, len(mm) * 2 * TOL_DA * 3 * len(d) / span)
                lst.append((r, mm, d, prec, 1 - (1 - p1) ** 2))
        peaks[qid] = lst
    rows_need = np.flatnonzero(need)
    uniq = pd.unique(c_sig.smiles.values[rows_need])
    tabs = dict(zip(uniq, _map_chunks(_bt_chunk, uniq, workers)))
    log(f'  btml bond tables: {len(uniq)} structures ({time.time() - t0:.0f}s); decoy rows {int(dec.sum())}')
    P_row, X_parts, Y_parts = [], [], []
    rowpos = np.arange(len(c_sig))
    for qid, g in c_sig.groupby('qid', sort=False):
        lst = peaks.get(qid)
        if not lst:
            continue
        for r, smi in zip(rowpos[c_sig.index.get_indexer(g.index)], g.smiles.values):
            if not need[r]:
                continue
            tb = tabs[smi]
            if tb is None or len(tb[0]) == 0:
                continue
            mA, mB = tb[0], tb[1]
            for (sr, mm, d, prec, pp) in lst:
                inA = (mA >= 49) & (mA <= prec - 17)
                inB = (mB >= 49) & (mB <= prec - 17)
                v = inA | inB
                if not v.any():
                    continue
                h = (_frag_hits(mA, mm, d, 1, TOL_DA, TOL_PPM) & inA) | \
                    (_frag_hits(mB, mm, d, 1, TOL_DA, TOL_PPM) & inB)
                nv = int(v.sum())
                P_row.append(np.full(nv, r, np.int32))
                X_parts.append(np.hstack([tb[2][v], np.repeat(CF[sr:sr + 1], nv, axis=0)]))
                Y_parts.append(h[v])
    P_row = np.concatenate(P_row); X = np.vstack(X_parts); Y = np.concatenate(Y_parts)
    log(f'  btml training pairs: {len(P_row)} ({time.time() - t0:.0f}s)')
    res = {}
    for k in folds:
        trr = train_base if k == 'P' else train_base & (fold != k)
        sel_t = np.flatnonzero(trr[P_row] & truth[P_row])
        sel_d = np.flatnonzero(trr[P_row] & dec[P_row])
        mt = _lgb_btml(X[sel_t], Y[sel_t].astype(np.float32), seed=seed, threads=threads)
        md = _lgb_btml(X[sel_d], Y[sel_d].astype(np.float32), seed=seed, threads=threads)
        res[k] = dict(truth=mt.model_to_string(), decoy=md.model_to_string(), n_truth=int(len(sel_t)),
                      n_decoy=int(len(sel_d)), hit_truth=float(Y[sel_t].mean()), hit_decoy=float(Y[sel_d].mean()))
        log(f'  btml fold {k}: train pairs truth {len(sel_t)} decoy {len(sel_d)} ({time.time() - t0:.0f}s)')
    return res


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _versions():
    out = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__)
    for m in ('lightgbm', 'rdkit', 'numba', 'pyarrow'):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def _write_state(out_dir, fitted_on, bt, btml, np_model_src, extra):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(bt, open(out_dir / 'bt_rates.json', 'w'))
    for nm, txt in (('btml_truth', btml['truth']), ('btml_decoy', btml['decoy'])):
        with gzip.GzipFile(out_dir / f'{nm}.txt.gz', 'wb', mtime=0) as f:
            f.write(txt.encode('utf-8'))
    shutil.copyfile(np_model_src, out_dir / 'publicnp.model.gz')
    (out_dir / 'NP_SCORE_LICENSE.txt').write_text(NP_LICENSE, encoding='utf-8')
    files = {p.name: dict(bytes=p.stat().st_size, sha256=_sha256(p)) for p in sorted(out_dir.iterdir())
             if p.is_file() and p.name != 'manifest.json'}
    man = dict(format_version=FORMAT_VERSION, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               fitted_on=fitted_on, columns=COLUMNS, definition_notes=DEFINITION_NOTES, versions=_versions(),
               bt=dict(n_keys=len(bt['keys']) - 1, gt=bt['gt'], gd=bt['gd'], n_train_rows=bt['n_train_rows']),
               btml=dict(n_truth_pairs=btml['n_truth'], n_decoy_pairs=btml['n_decoy'], hit_truth=btml['hit_truth'],
                         hit_decoy=btml['hit_decoy'], params='signals_btml._lgb seed 0, 300 rounds, num_threads 6'),
               files=files, **extra)
    json.dump(man, open(out_dir / 'manifest.json', 'w'), indent=1)
    return man


def fit_state(bench_dir, out_dir, workers=6, folds=(), folds_dir=None, log=print, np_model=None):
    """Fits the deployable state the bench applied to P-panel queries (all F-panel S2 training rows) into out_dir.
    folds: optional identity folds (0..4) whose fold-specific states (bench F-panel test rows) go to folds_dir/fold{k}
    for parity tests only."""
    t0 = time.time()
    bench_dir = Path(bench_dir)
    q, c, spectra, sig, mi = bench_signal_rows(bench_dir)
    c_sig = c.loc[sig].copy()
    iso_rows = mi[sig]
    log(f'signal rows {len(c_sig)} (iso {int(mi.sum())}); queries {c_sig.qid.nunique()}')
    fl = ['P'] + [int(k) for k in folds]
    bt = _fit_bt(q, c_sig, spectra, iso_rows, fl, workers, log)
    btml = _fit_btml(q, c_sig, spectra, iso_rows, fl, workers, log)
    if np_model is None:
        from rdkit import RDConfig
        np_model = os.path.join(RDConfig.RDContribDir, 'NP_Score', 'publicnp.model.gz')
    extra = dict(bench=dict(dir=bench_dir.name, signal_rows=int(len(c_sig)), queries=int(c_sig.qid.nunique())))
    mans = {}
    for k in fl:
        if k == 'P':
            d = Path(out_dir)
            fitted = 'all F-panel S2 training rows (bench fold P: state applied to P-panel queries)'
        else:
            if folds_dir is None:
                raise ValueError('folds_dir required for fold states')
            d = Path(folds_dir) / f'fold{k}'
            fitted = f'F-panel S2 training rows with grp_fold != {k} (bench fold {k}; parity tests only)'
        mans[k] = _write_state(d, fitted, bt[k], btml[k], np_model, extra)
    log(f'state written ({time.time() - t0:.0f}s)')
    return mans

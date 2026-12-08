"""A13 + A15: bond-type cleavage propensities for the missing-fragment likelihood (sigbench_20261202).

fr_llr (wave 1) was the only wave-1 signal with a positive interval over the ISO+ base. It scores the
fraction of predicted single-cleavage fragments that are observed, with one fixed rate for every bond. Here the
rate depends on the bond type (MetFrag statistical scoring / molDiscovery idea):

  For every non-ring bond of a candidate, both single-cleavage fragments are predicted (neutral masses); the
  cleavage is observed in a spectrum when either fragment appears as an ion (adduct deltas of the public engine,
  +-1 H, 0.01 Da / 15 ppm) inside 49 Da .. precursor-17. Bond type = elements/aromaticity of both atoms, bond
  order, ring attachment (chain-chain / ring-chain / ring-ring), alpha to a carbonyl, glycosidic C-O, and the
  size of the smaller side.
  Rates are estimated on training identity folds only (F panels by fold; P uses all F):
    pt_b = P(observed | type, truth structure), pd_b = P(observed | type, same-formula decoy of the same query),
    both smoothed towards their global rates (20 pseudo-counts).
  bt_llr    mean over cleavages of the truth-vs-chance LLR (chance = peak density), max over spectra
  bt_nb     naive-Bayes truth-vs-decoy LLR summed over cleavages, mean over spectra
  bt_nbmax  same, max over spectra
  bt_prec   fraction of predicted cleavages observed (type-free control), max over spectra
A14 / E19 (MS-FINDER hydrogen-rearrangement rules), sensitivity form: hshift = number of H atoms a fragment may
gain or lose (default 1, as in the public engine); hshift 0 and 2 are run as variants (prefix bth0 / bth2), with the
chance rate scaled by the number of shifts tried.
B18 (weakest-part evidence, cross-linking proteomics): an explanation should be supported on both sides of a split.
  bt_both   among cleavages with both fragments inside the window, fraction with BOTH fragments observed, max over
            spectra
  bt_major  same, only for major splits (both sides >= 4 heavy atoms)
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
V3CODE = os.environ.get('V3CODE', str(HERE / 'data' / 'code'))
if V3CODE not in sys.path:
    sys.path.insert(0, V3CODE)

TOL_DA, TOL_PPM = 0.01, 15.0
MASS = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668}


def cleavages(smi):
    """(massA, massB, key, smaller-side heavy atoms) for every non-ring bond, or None."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    atoms = list(m.GetAtoms())
    n = len(atoms)
    am = np.array([MASS.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * MASS['H'] for a in atoms])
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


def _clv_worker(smiles):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [cleavages(s) for s in smiles]


def all_cleavages(smiles, workers=6):
    from multiprocessing import Pool
    chunks = np.array_split(np.asarray(smiles, dtype=object), max(1, workers * 8))
    with Pool(workers) as pool:
        parts = pool.map(_clv_worker, [list(ch) for ch in chunks])
    return [x for p in parts for x in p]


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, iso_rows: np.ndarray,
            workers: int = 6, hshift: int = 1, prefix: str = 'bt') -> pd.DataFrame:
    """iso_rows: boolean array aligned with c_sig, True for same-formula rows of S2 queries (training decoys)."""
    from casmi import frag as fragmod
    from signals_frag import _frag_hits, prep_peaks
    t0 = time.time()
    uniq = pd.unique(c_sig.smiles.values)
    clv = all_cleavages(uniq, workers)
    cmap = dict(zip(uniq, clv))
    print(f'  bt cleavages: {len(uniq)} structures ({time.time() - t0:.0f}s)', flush=True)
    key_id = {}
    spec_by_q = {k: v for k, v in spectra.groupby('qid')}
    # per row: (key ids [k], hits [S, k] bool, p0 [S])
    recs = [None] * len(c_sig)
    qids = c_sig.qid.values
    pos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    for qid, g in c_sig.groupby('qid', sort=False):
        sp = spec_by_q.get(qid)
        if sp is None:
            continue
        peaks = []
        for mz, it, prec, ad in zip(sp.mz, sp.it, sp.prec, sp.adduct):
            mm, ww = prep_peaks(mz, it, prec)
            if len(mm) >= 2:
                d = np.array(fragmod.ion_deltas(ad), np.float64)
                span = max(prec - 30.0, 50.0)
                p1 = min(0.5, len(mm) * 2 * TOL_DA * (2 * hshift + 1) * len(d) / span)
                peaks.append((mm, d, prec, 1 - (1 - p1) ** 2))
        if not peaks:
            continue
        for ridx, smi in zip(pos.reindex(g.index).values, g.smiles.values):
            cv = cmap.get(smi)
            if cv is None or len(cv[0]) == 0:
                continue
            mA, mB, keys, small_n = cv
            kid = np.array([key_id.setdefault(k, len(key_id)) for k in keys], np.int32)
            H = np.zeros((len(peaks), len(kid)), bool)
            V = np.zeros((len(peaks), len(kid)), bool)
            HB = np.zeros((len(peaks), len(kid)), bool)
            VB = np.zeros((len(peaks), len(kid)), bool)
            p0 = np.zeros(len(peaks))
            for s, (mm, d, prec, pp) in enumerate(peaks):
                inA = (mA >= 49) & (mA <= prec - 17)
                inB = (mB >= 49) & (mB <= prec - 17)
                hA = _frag_hits(mA, mm, d, hshift, TOL_DA, TOL_PPM) & inA
                hB = _frag_hits(mB, mm, d, hshift, TOL_DA, TOL_PPM) & inB
                H[s] = hA | hB
                V[s] = inA | inB
                HB[s] = hA & hB
                VB[s] = inA & inB
                p0[s] = pp
            recs[ridx] = (kid, H, V, p0, HB, VB, small_n >= 4)
    print(f'  bt hits computed ({time.time() - t0:.0f}s): {len(key_id)} bond types', flush=True)
    nk = len(key_id)
    qi = q.set_index('qid')
    panel = qi.panel.reindex(qids).values
    fold = qi.grp_fold.reindex(qids).values
    scen = qi.scenario.reindex(qids).values
    truth = c_sig.is_truth.values.astype(bool)
    train_base = (panel != 'P') & (scen == 'S2')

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
        return np.clip(pt, 1e-3, 1 - 1e-3), np.clip(pdd, 1e-3, 1 - 1e-3), gt, gd

    out = np.full((len(c_sig), 6), np.nan)
    for k in list(range(5)) + ['P']:
        if k == 'P':
            tr = train_base
            te = panel == 'P'
        else:
            tr = train_base & (fold != k)
            te = (panel != 'P') & (fold == k)
        pt, pdd, gt, gd = rates(tr)
        lt, lnt = np.log(pt), np.log(1 - pt)
        lnb_h = np.log(pt / pdd); lnb_m = np.log((1 - pt) / (1 - pdd))
        for r in np.flatnonzero(te):
            rec = recs[r]
            if rec is None:
                continue
            kid, H, V, p0, HB, VB, major = rec
            nv = V.sum(1)
            ok = nv > 0
            if not ok.any():
                continue
            llr = ((H * (lt[kid] - np.log(p0)[:, None]) + (~H) * (lnt[kid] - np.log(1 - p0)[:, None])) * V).sum(1)
            nb = ((H * lnb_h[kid] + (~H) * lnb_m[kid]) * V).sum(1)
            prec = (H & V).sum(1) / np.maximum(nv, 1)
            nb2 = VB.sum(1)
            both = np.nan
            if (nb2 > 0).any():
                both = np.max((HB.sum(1) / np.maximum(nb2, 1))[nb2 > 0])
            vm = VB & major[None, :]
            nm = vm.sum(1)
            maj = np.max(((HB & vm).sum(1) / np.maximum(nm, 1))[nm > 0]) if (nm > 0).any() else np.nan
            out[r] = [np.max(llr[ok] / nv[ok]), np.mean(nb[ok]), np.max(nb[ok]), np.max(prec[ok]), both, maj]
        print(f'  bt fold {k}: global truth rate {gt:.3f}, decoy rate {gd:.3f} ({time.time() - t0:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=[f'{prefix}_{x}' for x in
                                                         ['llr', 'nb', 'nbmax', 'prec', 'both', 'major']])

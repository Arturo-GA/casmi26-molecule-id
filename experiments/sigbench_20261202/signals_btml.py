"""A13b: learned bond-cleavage model for the missing-fragment likelihood (sigbench_20261202).

bt_llr (A13 + A15) passed the protocol with cleavage rates looked up in a table keyed by a coarse bond type
(elements | order | ring attachment | alpha-carbonyl | glycosidic | size bin, 20 pseudo-counts). Here the rate is
predicted by a LightGBM classifier from a richer bond environment and the spectrum context:

  bond      elements / aromaticity / ring membership and smallest ring size / heavy degree / H count of the atom on
            the smaller side and of the atom on the larger side, bond order and conjugation, carbonyl carbon on
            either side, ester / amide / ether / glycosidic / benzylic flags, smaller side heavy atoms, mass,
            heteroatoms, rings-plus-double-bonds and basic N, larger side heteroatoms and basic N, mass fraction
  spectrum  polarity, collision energy (eV, NaN kept), adduct, instrument class, precursor m/z, peak count
  label     the cleavage is observed (either fragment as an ion, adduct deltas of the public engine, +-1 H,
            0.01 Da / 15 ppm, inside 49 Da .. precursor-17), exactly as in signals_bt
Training pairs (bond x spectrum) come from the truth structures of F-panel S2 queries of the other identity folds
(P: all F); a second model is fitted on a subsample of same-formula decoys (pd) for the naive-Bayes variant.
  btml_llr  mean over valid bonds of the truth-vs-chance LLR (chance = peak density), max over spectra
  btml_nb   naive-Bayes truth-vs-decoy LLR summed over bonds, mean over spectra
  btml_ll   mean log-likelihood of the observed pattern under the truth model, max over spectra
"""
from __future__ import annotations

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
BOND_FEATS = ['z_s', 'z_l', 'ar_s', 'ar_l', 'ring_s', 'ring_l', 'rsz_s', 'rsz_l', 'deg_s', 'deg_l', 'hs_s', 'hs_l',
              'order', 'conj', 'co_s', 'co_l', 'ester', 'amide', 'ether', 'gly', 'benzyl', 'n_small', 'm_small',
              'het_small', 'rdb_small', 'bn_small', 'het_large', 'bn_large', 'frac_small', 'n_total']
CTX_FEATS = ['mode', 'ce', 'adduct', 'instr', 'prec', 'npk']
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+Cl]-', '[M+K]+',
           '[M-2H2O+H]+', '[M-H2O-H]-']


def bond_table(smi):
    """(massA, massB, features[nb, len(BOND_FEATS)]) for every non-ring bond (A = smaller side), or None."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    atoms = list(m.GetAtoms())
    n = len(atoms)
    hs = np.array([a.GetTotalNumHs() for a in atoms], np.int64)
    am = np.array([MASS.get(a.GetSymbol(), 0.0) + hs[i] * MASS['H'] for i, a in enumerate(atoms)])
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
        # rings plus double bonds of the smaller side as a neutral closed-shell fragment (+1 H at the cut)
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


def _bt_worker(smiles):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [bond_table(s) for s in smiles]


def all_tables(smiles, workers=6):
    from multiprocessing import Pool
    chunks = np.array_split(np.asarray(smiles, dtype=object), max(1, workers * 8))
    with Pool(workers) as pool:
        parts = pool.map(_bt_worker, [list(ch) for ch in chunks])
    return [x for p in parts for x in p]


def _lgb(X, y, seed=0, rounds=300):
    import lightgbm as lgb
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  seed=seed, num_threads=int(os.environ.get('OMP_NUM_THREADS', '6')))
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, iso_rows: np.ndarray,
            workers: int = 6, decoys_per_query: int = 4, seed: int = 0) -> pd.DataFrame:
    from casmi import frag as fragmod
    from signals_frag import _frag_hits, prep_peaks
    t0 = time.time()
    uniq = pd.unique(c_sig.smiles.values)
    tabs = all_tables(uniq, workers)
    # global bond feature matrix
    s_off = np.zeros(len(uniq) + 1, np.int64)
    for k, tb in enumerate(tabs):
        s_off[k + 1] = s_off[k] + (0 if tb is None else len(tb[0]))
    BF = np.zeros((s_off[-1], len(BOND_FEATS)), np.float32)
    for k, tb in enumerate(tabs):
        if tb is not None and len(tb[0]):
            BF[s_off[k]:s_off[k + 1]] = tb[2]
    sidx = pd.Series(np.arange(len(uniq)), index=uniq)
    print(f'  btml bond tables: {len(uniq)} structures, {len(BF)} bonds ({time.time() - t0:.0f}s)', flush=True)
    # spectrum contexts
    spectra = spectra.reset_index(drop=True)
    ad_code = {a: i for i, a in enumerate(ADDUCTS)}
    CF = np.column_stack([np.where(spectra['mode'].astype(float).values > 0, 1.0, -1.0),
                          spectra.ce.astype(float).values,
                          spectra.adduct.map(ad_code).fillna(len(ADDUCTS)).astype(float).values,
                          spectra.instr.astype(float).values,
                          spectra.prec.astype(float).values,
                          np.array([len(x) for x in spectra.mz], float)]).astype(np.float32)
    spec_rows = {k: v.index.values for k, v in spectra.groupby('qid')}
    peaks = {}
    for qid, ii in spec_rows.items():
        lst = []
        for r in ii:
            mm, ww = prep_peaks(spectra.mz.iat[r], spectra.it.iat[r], spectra.prec.iat[r])
            if len(mm) >= 2:
                prec = float(spectra.prec.iat[r])
                d = np.array(fragmod.ion_deltas(spectra.adduct.iat[r]), np.float64)
                span = max(prec - 30.0, 50.0)
                p1 = min(0.5, len(mm) * 2 * TOL_DA * 3 * len(d) / span)
                lst.append((r, mm, d, prec, 1 - (1 - p1) ** 2))
        peaks[qid] = lst
    # pairs (row, spectrum, global bond) with hit labels and chance rates
    P_row, P_spec, P_bond, P_hit, P_p0 = [], [], [], [], []
    rowpos = np.arange(len(c_sig))
    for qid, g in c_sig.groupby('qid', sort=False):
        lst = peaks.get(qid)
        if not lst:
            continue
        for r, smi in zip(rowpos[c_sig.index.get_indexer(g.index)], g.smiles.values):
            k = sidx[smi]; tb = tabs[k]
            if tb is None or len(tb[0]) == 0:
                continue
            mA, mB = tb[0], tb[1]
            gb = np.arange(s_off[k], s_off[k + 1])
            for (sr, mm, d, prec, pp) in lst:
                inA = (mA >= 49) & (mA <= prec - 17)
                inB = (mB >= 49) & (mB <= prec - 17)
                v = inA | inB
                if not v.any():
                    continue
                h = (_frag_hits(mA, mm, d, 1, TOL_DA, TOL_PPM) & inA) | (_frag_hits(mB, mm, d, 1, TOL_DA, TOL_PPM) & inB)
                nv = int(v.sum())
                P_row.append(np.full(nv, r, np.int32)); P_spec.append(np.full(nv, sr, np.int32))
                P_bond.append(gb[v].astype(np.int32)); P_hit.append(h[v]); P_p0.append(np.full(nv, pp, np.float32))
    P_row = np.concatenate(P_row); P_spec = np.concatenate(P_spec); P_bond = np.concatenate(P_bond)
    P_hit = np.concatenate(P_hit); P_p0 = np.concatenate(P_p0)
    print(f'  btml pairs: {len(P_row)} (hit rate {P_hit.mean():.3f}) ({time.time() - t0:.0f}s)', flush=True)

    qi = q.set_index('qid')
    qids = c_sig.qid.values
    panel = qi.panel.reindex(qids).values; fold = qi.grp_fold.reindex(qids).values
    scen = qi.scenario.reindex(qids).values
    truth = c_sig.is_truth.values.astype(bool)
    train_base = (panel != 'P') & (scen == 'S2')
    rng = np.random.default_rng(seed)
    # decoy subsample: up to decoys_per_query same-formula decoys per training query
    dec = np.zeros(len(c_sig), bool)
    cand = np.flatnonzero(train_base & iso_rows & ~truth)
    if len(cand):
        dq = pd.Series(cand).groupby(qids[cand]).apply(
            lambda s: s.sample(min(decoys_per_query, len(s)), random_state=int(rng.integers(1 << 30))).values)
        dec[np.concatenate(dq.values)] = True

    def X_of(sel):
        return np.hstack([BF[P_bond[sel]], CF[P_spec[sel]]])

    out = np.full((len(c_sig), 3), np.nan)
    pair_fold = fold[P_row]; pair_panel = panel[P_row]
    for k in list(range(5)) + ['P']:
        if k == 'P':
            trr = train_base; te_pairs = pair_panel == 'P'
        else:
            trr = train_base & (fold != k); te_pairs = (pair_panel != 'P') & (pair_fold == k)
        sel_t = np.flatnonzero(trr[P_row] & truth[P_row])
        sel_d = np.flatnonzero(trr[P_row] & dec[P_row])
        mt = _lgb(X_of(sel_t), P_hit[sel_t].astype(np.float32), seed=seed)
        md = _lgb(X_of(sel_d), P_hit[sel_d].astype(np.float32), seed=seed)
        te = np.flatnonzero(te_pairs)
        pt = np.empty(len(te), np.float64); pd_ = np.empty(len(te), np.float64)
        for a in range(0, len(te), 1_000_000):
            ch = te[a:a + 1_000_000]
            Xc = X_of(ch)
            pt[a:a + len(ch)] = mt.predict(Xc); pd_[a:a + len(ch)] = md.predict(Xc)
        pt = np.clip(pt, 1e-3, 1 - 1e-3); pd_ = np.clip(pd_, 1e-3, 1 - 1e-3)
        h = P_hit[te]; p0 = P_p0[te].astype(np.float64)
        llr = np.where(h, np.log(pt / p0), np.log((1 - pt) / (1 - p0)))
        nb = np.where(h, np.log(pt / pd_), np.log((1 - pt) / (1 - pd_)))
        ll = np.where(h, np.log(pt), np.log(1 - pt))
        key = P_row[te].astype(np.int64) * 100000 + P_spec[te].astype(np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        s_llr = np.bincount(inv, llr) / cnt; s_nb = np.bincount(inv, nb); s_ll = np.bincount(inv, ll) / cnt
        rr = (uk // 100000).astype(np.int64)
        d = pd.DataFrame({'r': rr, 'llr': s_llr, 'nb': s_nb, 'll': s_ll})
        agg = d.groupby('r').agg(llr=('llr', 'max'), nb=('nb', 'mean'), ll=('ll', 'max'))
        out[agg.index.values, 0] = agg.llr.values; out[agg.index.values, 1] = agg.nb.values
        out[agg.index.values, 2] = agg.ll.values
        print(f'  btml fold {k}: train pairs truth {len(sel_t)} decoy {len(sel_d)}, test pairs {len(te)} '
              f'({time.time() - t0:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=['btml_llr', 'btml_nb', 'btml_ll'])

"""K02 fragment-conservation transfer from structural neighbours (sigbench_20261202, 3-dic-2026).

Complement of K01 for positional isomers. K01 scores a candidate by how well the real spectra of its structural
neighbours match the query; two positional isomers that share the same neighbours get the same K01. K02 looks at the
neighbour's spectrum peak by peak (idea of ModiFinder-style site localisation):
  * the peaks of neighbour N's best-matching library spectrum are annotated with N's in-silico fragments
    (acyclic single cuts and two-bond ring cuts; ion = fragment +-H), each fragment with a structure key
    (canonical fragment SMILES without stereo);
  * each annotated peak is observed in the query directly (same m/z) and/or shifted by delta = M_query - M_N;
  * for candidate C, a peak is "conserved" if some fragment explaining it has a key that C also produces.
    Conserved fragments should appear directly; non-conserved ones should not appear directly (they carry the
    structural difference and may appear shifted).
  score(C, N) = sum_p w_p [cons*direct + (1-cons)*shift_only - cons*shift_only - (1-cons)*direct_only]
                / sum_p w_p over annotated peaks seen directly or shifted (w_p = engine peak weights)
  K02(C) = sum_N tan^4 score(C, N) / sum_N tan^4 over the 3 closest K01 neighbours (same exclusions as K01).
Signals: k2_score (above), k2_cons (share of directly seen peak weight that C conserves), k2_xiso (score without
same-mass neighbours: deployable variant).
"""
from __future__ import annotations

import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
V3CODE = os.environ.get('V3CODE', str(HERE / 'data' / 'code'))
if V3CODE not in sys.path:
    sys.path.insert(0, V3CODE)
WORK = HERE / 'data' / 'work'
AUX = HERE / 'data' / 'aux'
SIGCACHE = HERE / 'data' / 'signals'
NNB = 3
H, PROTON = 1.007825, 1.007276
TOL, PPM, FLOOR, TOPK, POWER, ENTW = 0.01, 20.0, 0.002, 256, 1.0, True
COLS = ['k2_score', 'k2_cons', 'k2_xiso']


def _key64(s):
    b = s.encode()
    return ((zlib.crc32(b) << 32) | zlib.crc32(b[::-1])) & 0x7FFFFFFFFFFFFFFF


def fragments(smiles):
    """(keys int64, neutral masses float64) of acyclic single cuts and two-bond ring cuts (both pieces)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdchem
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None or m.GetNumAtoms() < 3:
        return np.zeros(0, np.int64), np.zeros(0)
    am = np.array([a.GetMass() for a in m.GetAtoms()])
    hm = np.array([a.GetTotalNumHs() for a in m.GetAtoms()], np.float64)
    pt = Chem.GetPeriodicTable()
    mono = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) for a in m.GetAtoms()])
    n = m.GetNumAtoms()
    adj = [[] for _ in range(n)]
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append((j, b.GetIdx())); adj[j].append((i, b.GetIdx()))

    def comp(start, cut):
        seen = {start}; st = [start]
        while st:
            x = st.pop()
            for y, bi in adj[x]:
                if bi in cut or y in seen:
                    continue
                seen.add(y); st.append(y)
        return seen

    pieces = set()
    ri = m.GetRingInfo()
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != rdchem.BondType.SINGLE:
            continue
        a = comp(b.GetBeginAtomIdx(), {b.GetIdx()})
        if len(a) < n:
            pieces.add(frozenset(a)); pieces.add(frozenset(set(range(n)) - a))
    for ring in ri.BondRings():
        rb = list(ring)
        for x in range(len(rb)):
            for y in range(x + 2, len(rb)):
                if x == 0 and y == len(rb) - 1:
                    continue
                cut = {rb[x], rb[y]}
                a = comp(m.GetBondWithIdx(rb[x]).GetBeginAtomIdx(), cut)
                if len(a) < n:
                    pieces.add(frozenset(a)); pieces.add(frozenset(set(range(n)) - a))
    keys, masses = [], []
    for p in pieces:
        if len(p) < 2:
            continue
        idx = sorted(p)
        try:
            k = Chem.MolFragmentToSmiles(m, atomsToUse=idx, isomericSmiles=False, canonical=True)
        except Exception:
            continue
        keys.append(_key64(k)); masses.append(float(mono[idx].sum() + hm[idx].sum() * H))
    return np.array(keys, np.int64), np.array(masses)


def _frag_chunk(smiles):
    return [fragments(s) for s in smiles]


def frag_table(smiles, workers):
    parts = np.array_split(np.asarray(smiles, dtype=object), max(1, 16 * workers))
    with Pool(workers) as pool:
        res = pool.map(_frag_chunk, [list(p) for p in parts])
    return [x for r in res for x in r]


# ----------------------------------------------------------------------------------- worker
_W = {}


def _init(rep, nb_frag, c_keys, lib_mass):
    import numba
    numba.set_num_threads(1)
    from casmi import spectra as sp
    _W.update(sp=sp, nb_frag=nb_frag, c_keys=c_keys, lib_mass=lib_mass)
    rs = rep.sid.values
    _W['rep'] = (rep['mode'].values.astype(np.int64), rep.lib.values.astype(np.int64), rep.row.values.astype(np.int64),
                 np.searchsorted(rs, np.arange(max(int(rs.max()), len(lib_mass)) + 2)))
    _W['off'] = np.asarray(np.load(WORK / 'spec_off.npy', mmap_mode='r'))
    _W['mz'] = np.asarray(np.load(WORK / 'spec_mz.npy', mmap_mode='r'))
    _W['it'] = np.asarray(np.load(WORK / 'spec_it.npy', mmap_mode='r'))


def _has(qm, x, tol, ppm):
    j = np.searchsorted(qm, x)
    t = np.maximum(tol, x * ppm * 1e-6)
    lo = np.abs(qm[np.clip(j - 1, 0, len(qm) - 1)] - x) <= t
    hi = np.abs(qm[np.clip(j, 0, len(qm) - 1)] - x) <= t
    return lo | hi


def _query(task):
    """task: (qid, target, s1, qlib, grp_sids, qspec, rows[], nb[k] = list of (sid, tan, iso)) -> rows, sig."""
    qid, target, s1, qlib, grp_sids, qspec, rows, cidx, nbs = task
    sp = _W['sp']; nb_frag = _W['nb_frag']; c_keys = _W['c_keys']; lib_mass = _W['lib_mass']
    rmode, rlib, rrow, starts = _W['rep']
    off, mz, it = _W['off'], _W['mz'], _W['it']
    ev = {}
    for sid in {s for nb in nbs for s, _, _ in nb}:
        fk, fm = nb_frag.get(sid, (np.zeros(0, np.int64), np.zeros(0)))
        r0, r1 = starts[sid], starts[sid + 1]
        best = (-1.0, None)
        for md, (qm, qp) in qspec.items():
            sel = np.arange(r0, r1)[rmode[r0:r1] == md]
            if s1 and sid in grp_sids:
                sel = sel[rlib[sel] != qlib]
            for rr in sel:
                a, b = off[rrow[rr]], off[rrow[rr] + 1]
                cm, cp = sp.prep_query(mz[a:b], it[a:b], FLOOR, TOPK, POWER, ENTW)
                if len(cm) == 0:
                    continue
                v = sp.hybrid_sim(qm, qp, cm, cp, TOL, PPM, target - float(lib_mass[sid]))
                if v > best[0]:
                    best = (v, (md, qm, cm, cp))
        if best[1] is None or len(fk) == 0:
            ev[sid] = None
            continue
        md, qm, cm, cp = best[1]
        delta = target - float(lib_mass[sid])
        direct = _has(qm, cm, TOL, PPM)
        shifted = _has(qm, cm + delta, TOL, PPM) if abs(delta) > 0.02 else np.zeros(len(cm), bool)
        # annotate peaks with fragments: ion = M_f + sign*PROTON + d*H, d in -2..+1 (pos) / -1..+2 (neg)
        ds = np.array([-2, -1, 0, 1]) if md > 0 else np.array([-1, 0, 1, 2])
        ion = (fm[:, None] + (PROTON if md > 0 else -PROTON) + ds[None, :] * H).ravel()
        fkey = np.repeat(fk, len(ds))
        o = np.argsort(ion); ion = ion[o]; fkey = fkey[o]
        ann = []
        for p in range(len(cm)):
            t = max(TOL, cm[p] * PPM * 1e-6)
            a = np.searchsorted(ion, cm[p] - t); b = np.searchsorted(ion, cm[p] + t, 'right')
            ann.append(set(fkey[a:b].tolist()) if b > a else None)
        ev[sid] = (cp, direct, shifted, ann)
    sig = np.full((len(rows), len(COLS)), np.nan)
    for k, nb in enumerate(nbs):
        ck = c_keys[cidx[k]]
        num = den = wsum = 0.0
        num_x = den_x = 0.0
        cons_w = dir_w = 0.0
        for sid, tan, iso in nb:
            e = ev.get(sid)
            if e is None:
                continue
            cp, direct, shifted, ann = e
            sc = cw = 0.0
            for p, A in enumerate(ann):
                if A is None or not (direct[p] or shifted[p]):
                    continue
                cons = 1.0 if (A & ck) else 0.0
                so = 1.0 if (shifted[p] and not direct[p]) else 0.0
                do = 1.0 if (direct[p] and not shifted[p]) else 0.0
                sc += cp[p] * (cons * float(direct[p]) + (1 - cons) * so - cons * so - (1 - cons) * do)
                cw += cp[p]
                if direct[p]:
                    cons_w += tan ** 4 * cp[p] * cons; dir_w += tan ** 4 * cp[p]
            if cw <= 0:
                continue
            w = tan ** 4
            num += w * sc / cw; den += w
            if not iso:
                num_x += w * sc / cw; den_x += w
        if den > 0:
            sig[k, 0] = num / den
        if dir_w > 0:
            sig[k, 1] = cons_w / dir_w
        if den_x > 0:
            sig[k, 2] = num_x / den_x
    return rows, sig


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, rows_mask: np.ndarray, workers: int = 6):
    """rows_mask: boolean over c_sig rows to score (ISO rows)."""
    import signals_knn as kn
    t = time.time()
    D = pd.read_parquet(SIGCACHE / 'knn_detail.parquet')
    D = D[D['rank'] < NNB]
    ts = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'smiles', 'mass'])
    lib_mass = np.full(int(ts.sid.max()) + 1, np.nan); lib_mass[ts.sid.values] = ts.mass.values
    tgt = q.set_index('qid').target
    D['iso'] = np.abs(lib_mass[D.sid.values] - tgt.reindex(D.qid.values).values) < 0.01
    cs = c_sig[rows_mask]
    key = pd.MultiIndex.from_arrays([cs.qid.values, cs.pid.values])
    D = D.set_index(['qid', 'pid']).loc[lambda d: d.index.isin(key)].reset_index()
    nb_sids = np.unique(D.sid.values)
    smi = ts.set_index('sid').smiles.reindex(nb_sids).values
    fr = frag_table(list(smi), workers)
    nb_frag = {int(s): f for s, f in zip(nb_sids, fr)}
    print(f'  k02 neighbour fragments {len(nb_sids)} ({time.time() - t:.0f}s)', flush=True)
    uniq = pd.unique(cs.smiles.values)
    frc = frag_table(list(uniq), workers)
    c_keys = [set(f[0].tolist()) for f in frc]
    crow = pd.Series(np.arange(len(uniq)), index=uniq)
    print(f'  k02 candidate fragments {len(uniq)} ({time.time() - t:.0f}s)', flush=True)
    rep = kn.rep_spectra()
    qspec = kn.query_spectra(spectra)
    st = pd.read_parquet(AUX / 'structures.parquet', columns=['inchikey14', 'identity_group']).drop_duplicates('inchikey14')
    ts2 = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'inchikey14'])
    g_of_sid = ts2.set_index('sid').inchikey14.map(st.set_index('inchikey14').identity_group)
    qi = q.set_index('qid')
    pos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    Dg = {qd: g for qd, g in D.groupby('qid')}
    tasks = []
    for qd, g in cs.groupby('qid', sort=True):
        if qd not in qspec or qd not in Dg:
            continue
        info = qi.loc[qd]
        dq = Dg[qd]
        by_pid = {p: list(zip(x.sid.astype(int), x.tan, x.iso)) for p, x in dq.groupby('pid')}
        grp_sids = set(int(s) for s in dq.sid.unique() if g_of_sid.get(int(s), -1) == int(info.grp))
        tasks.append((int(qd), float(info.target), info.scenario == 'S1', int(info.qlib), grp_sids, qspec[qd],
                      pos.reindex(g.index).values, crow.reindex(g.smiles.values).values,
                      [by_pid.get(p, []) for p in g.pid.values]))
    out = np.full((len(c_sig), len(COLS)), np.nan)
    with Pool(workers, initializer=_init, initargs=(rep, nb_frag, c_keys, lib_mass)) as pool:
        for n, (rows, sig) in enumerate(pool.imap_unordered(_query, tasks, chunksize=4)):
            out[rows] = sig
            if (n + 1) % 250 == 0:
                print(f'  k02 {n + 1}/{len(tasks)} queries ({time.time() - t:.0f}s)', flush=True)
    print(f'  k02 done {len(tasks)} queries ({time.time() - t:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=COLS)

"""K01 structure-neighbour spectral transfer ("kNN forward model") for sigbench_20261202 (3-dic-2026).

Hypothesis: the experimental spectra of a candidate's closest library structures predict the candidate's own
spectrum. Among same-formula isomers, a candidate whose nearest structural neighbours have spectra similar to the
query is more likely than one whose close neighbours have spectra that do not match.
Difference with the analog signals already tested (base ap/best_tan, A05/B17, A09 s2v): those go
spectrum -> top spectral analogs -> Tanimoto to the candidate, so they only see neighbours that match. K01 goes
candidate -> structural neighbours -> their spectra, so it also sees negative evidence (close neighbours that do
not match the query).

Neighbours: Morgan r2 2048-bit Tanimoto against the 275 810 library structures within +-200 Da of the query mass.
Excluded per query with the bench-builder rules: S2 every spectrum of the query identity group (the structure is
dropped); S1 only that group's spectra in the query library. The candidate itself is always excluded (same
InChIKey14 or same train sid), so the signal never contains the candidate's own library match (a library feature
the ISO base deliberately lacks). Top 10 neighbours with Tanimoto >= 0.2.
Similarity: hybrid shifted entropy similarity of the engine's analog search (casmi.spectra.search_shift, tol
0.01 Da / 20 ppm, shift = query mass - neighbour mass), query spectra merged per polarity, up to 3 spectra per
(neighbour, polarity) with the most clean peaks ([M+H]+ / [M-H]- first); s = max over them.
Signals per candidate (w = tan^4):
  kn_w4    sum w*s / sum w          main signal (weighted mean match of the neighbours)
  kn_top1  s of the most similar structure
  kn_max   max tan*s
  kn_sum4  sum w*s                  rewards close AND matching neighbours
  kn_neg   sum w*(1-s) / sum w * max tan   close neighbours that do not match (sign learnt by the blend)
Controls (no spectra): kn_ntan max Tanimoto to the library, kn_n5 number of neighbours with Tanimoto >= 0.5.
If the controls alone give the same gain, the effect is library proximity, not spectral transfer.
Output: DataFrame indexed like c_sig; detail table data/signals/knn_detail.parquet (qid, pid, rank, sid, tan, s).
"""
from __future__ import annotations

import os
import sys
import time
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
NBITS = 2048
NW = NBITS // 64
WIN = 200.0
TOPN = 10
TAN_MIN = 0.2
PER_STRUCT = 3
TOL, PPM, FLOOR, TOPK, POWER, ENTW = 0.01, 20.0, 0.002, 256, 1.0, True
COLS = ['kn_w4', 'kn_top1', 'kn_max', 'kn_sum4', 'kn_neg', 'kn_ntan', 'kn_n5']


# ------------------------------------------------------------------------------------------ fingerprints
def _fp_chunk(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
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


def fingerprints(smiles, workers):
    parts = np.array_split(np.asarray(smiles, dtype=object), max(1, 8 * workers))
    with Pool(workers) as pool:
        res = pool.map(_fp_chunk, [list(p) for p in parts])
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def library(workers):
    f = SIGCACHE / 'knn_lib.npz'
    if f.exists():
        d = np.load(f, allow_pickle=True)
        return {k: d[k] for k in d.files}
    t = time.time()
    ts = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'inchikey14', 'smiles', 'mass'])
    st = pd.read_parquet(AUX / 'structures.parquet', columns=['inchikey14', 'identity_group']).drop_duplicates('inchikey14')
    ts['grp'] = ts.inchikey14.map(st.set_index('inchikey14').identity_group).fillna(-1).astype(np.int64)
    fp, ok = fingerprints(ts.smiles.values, workers)
    ts = ts.assign(ok=ok)
    o = np.argsort(ts.mass.values, kind='mergesort')
    o = o[ok[o] & np.isfinite(ts.mass.values[o])]
    lib = dict(sid=ts.sid.values[o].astype(np.int64), mass=ts.mass.values[o].astype(np.float64),
               key=ts.inchikey14.values[o].astype(str), grp=ts.grp.values[o], fp=fp[o])
    np.savez(f, **lib)
    print(f'  knn library fingerprints {len(o)} ({time.time() - t:.0f}s)', flush=True)
    return lib


def rep_spectra():
    """Up to PER_STRUCT spectra per (sid, polarity): [M+H]+ / [M-H]- first, then most clean peaks."""
    m = pd.read_parquet(WORK / 'spec_meta.parquet', columns=['sid', 'mode', 'lib', 'adduct', 'n_clean'])
    m['row'] = np.arange(len(m), dtype=np.int64)
    m = m[(m.sid >= 0) & (m.n_clean >= 3)].copy()
    m['pri'] = (~m.adduct.isin(['[M+H]+', '[M-H]-'])).astype(np.int8)
    m = m.sort_values(['sid', 'mode', 'pri', 'n_clean'], ascending=[True, True, True, False])
    m = m.groupby(['sid', 'mode'], sort=False).head(PER_STRUCT)
    m = m.sort_values(['sid', 'mode', 'pri', 'n_clean'], ascending=[True, True, True, False]).reset_index(drop=True)
    return m[['sid', 'mode', 'lib', 'row']]


# ------------------------------------------------------------------------------------------ worker
_W = {}


def _init(lib, rep, cfp):
    import numba
    numba.set_num_threads(1)
    from casmi import spectra as sp
    _W['sp'] = sp
    _W['lib'] = lib
    rs = rep.sid.values
    starts = np.searchsorted(rs, np.arange(int(max(lib['sid'].max(), rs.max())) + 2))
    _W['rep'] = (rep['mode'].values.astype(np.int64), rep.lib.values.astype(np.int64), rep.row.values.astype(np.int64),
                 starts)
    _W['cfp'] = cfp
    # plain ndarray views of the memory maps (no copy; numba-friendly)
    _W['off'] = np.asarray(np.load(WORK / 'spec_off.npy', mmap_mode='r'))
    _W['mz'] = np.asarray(np.load(WORK / 'spec_mz.npy', mmap_mode='r'))
    _W['it'] = np.asarray(np.load(WORK / 'spec_it.npy', mmap_mode='r'))


def _query(task):
    """task: (qid, target, grp, s1, qlib, qspec{mode: (qm, qp)}, rows, cidx, ksid, tsid) -> (rows, signals, detail).
    ksid: library sid with the candidate's InChIKey14 (-1 if none); tsid: candidate train sid (-1 if none)."""
    qid, target, grp, s1, qlib, qspec, rows, cidx, ksid, tsid = task
    sp = _W['sp']; lib = _W['lib']; cfp = _W['cfp']
    rmode, rlib, rrow, starts = _W['rep']
    off, mz, it = _W['off'], _W['mz'], _W['it']
    a = np.searchsorted(lib['mass'], target - WIN, 'left'); b = np.searchsorted(lib['mass'], target + WIN, 'right')
    L = lib['fp'][a:b]
    lpop = np.bitwise_count(L).sum(1).astype(np.float64)
    lsid = lib['sid'][a:b]; lgrp = lib['grp'][a:b]; lmass = lib['mass'][a:b]
    in_grp = lgrp == grp
    drop_struct = in_grp if not s1 else np.zeros(len(lsid), bool)
    nb_list = []
    for k in range(len(rows)):
        f = cfp[cidx[k]]
        inter = np.bitwise_count(L & f).sum(1).astype(np.float64)
        tan = inter / np.maximum(lpop + float(np.bitwise_count(f).sum()) - inter, 1.0)
        tan[drop_struct] = -1.0
        tan[(lsid == ksid[k]) | (lsid == tsid[k])] = -1.0
        n_take = min(TOPN + 5, len(tan))
        if n_take == 0:
            nb_list.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        top = np.argpartition(-tan, n_take - 1)[:n_take]
        top = top[np.argsort(-tan[top], kind='mergesort')]
        top = top[tan[top] >= TAN_MIN][:TOPN]
        nb_list.append((top, tan[top]))
    # spectral similarity of every neighbour in the union
    uniq = np.unique(np.concatenate([x[0] for x in nb_list])) if nb_list else np.zeros(0, np.int64)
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
            sc = sp.search_shift(qm, qp, cand, shift, off, mz, it, TOL, PPM, FLOOR, TOPK, POWER, ENTW)
            if len(sc):
                best = max(best, float(sc.max()))
        s_of[int(j)] = best
    sig = np.full((len(rows), len(COLS)), np.nan)
    det = []
    for k, (top, tn) in enumerate(nb_list):
        if len(top) == 0:
            sig[k, 5] = 0.0; sig[k, 6] = 0.0
            continue
        s = np.array([s_of[int(j)] for j in top])
        w = tn ** 4
        sig[k] = [(w * s).sum() / w.sum(), s[0], (tn * s).max(), (w * s).sum(), (w * (1 - s)).sum() / w.sum() * tn[0],
                  tn[0], float((tn >= 0.5).sum())]
        for r, (j, t_, s_) in enumerate(zip(top, tn, s)):
            det.append((qid, rows[k], r, int(lsid[j]), float(t_), float(s_)))
    return rows, sig, det


# ------------------------------------------------------------------------------------------ driver
def query_spectra(spectra: pd.DataFrame):
    from casmi import spectra as sp
    out = {}
    for (qid, md), g in spectra.groupby(['qid', 'mode']):
        mode = 1 if str(md).startswith(('p', '+', '1')) else -1
        mm, ii = sp.merge_spectra([(np.asarray(a, np.float64), np.asarray(b, np.float64)) for a, b in zip(g.mz, g.it)])
        qm, qp = sp.prep_query(np.asarray(mm, np.float64), np.asarray(ii, np.float64), FLOOR, TOPK, POWER, ENTW)
        if len(qm):
            out.setdefault(int(qid), {})[mode] = (qm, qp)
    return out


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, workers: int = 6,
            max_queries: int = 0) -> pd.DataFrame:
    t = time.time()
    lib = library(workers)
    rep = rep_spectra()
    print(f'  knn reps {len(rep)} spectra for {rep.sid.nunique()} structures ({time.time() - t:.0f}s)', flush=True)
    uniq = pd.unique(c_sig.smiles.values)
    cfp, cok = fingerprints(uniq, workers)
    crow = pd.Series(np.arange(len(uniq)), index=uniq)
    print(f'  knn candidate fingerprints {len(uniq)} ({time.time() - t:.0f}s)', flush=True)
    qspec = query_spectra(spectra)
    from casmi import chem
    qi = q.set_index('qid')
    pos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    sid_of_key = pd.Series(lib['sid'], index=lib['key'])
    sid_of_key = sid_of_key[~sid_of_key.index.duplicated()]
    tasks = []
    for qid, g in c_sig.groupby('qid', sort=True):
        if qid not in qspec:
            continue
        info = qi.loc[qid]
        target = float(info.target)
        if not np.isfinite(target):
            sg = spectra[spectra.qid == qid]
            target = float(np.nanmedian(chem.neutral_mass(sg.prec.values, sg.adduct.values)))
        ci = crow.reindex(g.smiles.values).values
        okc = cok[ci]
        gg = g[okc]
        tasks.append((int(qid), target, int(info.grp), info.scenario == 'S1', int(info.qlib), qspec[qid],
                      pos.reindex(gg.index).values, ci[okc],
                      sid_of_key.reindex(gg.key.values).fillna(-1).values.astype(np.int64),
                      gg.train_sid.values.astype(np.int64)))
    if max_queries:
        tasks = tasks[:max_queries]
    out = np.full((len(c_sig), len(COLS)), np.nan)
    det = []
    with Pool(workers, initializer=_init, initargs=(lib, rep, cfp)) as pool:
        for n, (rows, sig, d) in enumerate(pool.imap_unordered(_query, tasks, chunksize=4)):
            out[rows] = sig
            det.extend(d)
            if (n + 1) % 250 == 0:
                print(f'  knn {n + 1}/{len(tasks)} queries ({time.time() - t:.0f}s)', flush=True)
    D = pd.DataFrame(det, columns=['qid', 'row', 'rank', 'sid', 'tan', 's'])
    D['pid'] = c_sig.pid.values[D.row.values]
    D.drop(columns='row').to_parquet(SIGCACHE / 'knn_detail.parquet', index=False)
    print(f'  knn done {len(tasks)} queries, {len(D)} neighbour rows ({time.time() - t:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=COLS)

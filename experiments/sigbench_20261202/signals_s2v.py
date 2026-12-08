"""A09 Spec2Vec-style analog channel (distributional peak similarity) for sigbench_20261202.

Spec2Vec learns peak / neutral-loss embeddings from co-occurrence, so two spectra can be similar without sharing
exact peaks. CPU stand-in (no gensim / torch): latent semantic analysis of the train spectral library.
  words      peaks (0.01-Da bins, 30 Da .. precursor-0.5, top 50 by intensity) and neutral losses (precursor - peak,
             5..200 Da) as a second vocabulary, sqrt-intensity weights, document frequency >= 5;
  library    up to 2 spectra per (structure, polarity), the ones with most clean peaks;
  embedding  TF-IDF rows -> truncated SVD (128 dims) -> L2 normalised;
  search     cosine between query spectra and library spectra of the same polarity whose neutral mass is within
             200 Da of the query mass, with the scenario exclusions of the bench builder (S2: every spectrum of the
             query identity group; S1: that group's spectra in the query library); best spectrum per structure,
             top 10 structures per query.
Signals (self structure excluded, as in wave-2 analog signals):
  s2v_tan  sim^2-weighted Tanimoto of the candidate to the top-10 LSA analogs
  s2v_max  max over analogs of sim x Tanimoto
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
WORK = HERE / 'data' / 'work'
AUX = HERE / 'data' / 'aux'
BENCH = HERE / 'data' / 'bench'
SIGCACHE = HERE / 'data' / 'signals'
BIN = 0.01
LOSS_OFF = 10_000_000


def _words(mz, it, prec, topk=50):
    keep = (mz > 30) & (mz < prec - 0.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    if len(mz) > topk:
        sel = np.argpartition(-it, topk - 1)[:topk]
        mz, it = mz[sel], it[sel]
    w = np.sqrt(it / it.max()).astype(np.float32)
    pk = np.round(mz / BIN).astype(np.int64)
    loss = prec - mz
    lk = (loss >= 5) & (loss <= 200)
    ids = np.concatenate([pk, LOSS_OFF + np.round(loss[lk] / BIN).astype(np.int64)])
    ws = np.concatenate([w, w[lk]])
    return ids, ws


def build_embedding(n_comp=128, per_struct=2, min_df=5, seed=0):
    from scipy import sparse
    from sklearn.decomposition import TruncatedSVD
    t = time.time()
    meta = pd.read_parquet(WORK / 'spec_meta.parquet', columns=['precursor_mz', 'sid', 'lib', 'mode', 'nm', 'n_clean'])
    meta['row'] = np.arange(len(meta))
    meta = meta[(meta.sid >= 0) & np.isfinite(meta.nm) & (meta.n_clean >= 3)]
    meta = meta.sort_values(['sid', 'mode', 'n_clean'], ascending=[True, True, False])
    meta = meta.groupby(['sid', 'mode'], sort=False).head(per_struct).sort_values('row').reset_index(drop=True)
    off = np.load(WORK / 'spec_off.npy', mmap_mode='r')
    mzs = np.load(WORK / 'spec_mz.npy', mmap_mode='r')
    its = np.load(WORK / 'spec_it.npy', mmap_mode='r')
    rows_i, cols, vals = [], [], []
    for i, (r, prec) in enumerate(zip(meta.row.values, meta.precursor_mz.values)):
        a, b = int(off[r]), int(off[r + 1])
        ids, ws = _words(np.asarray(mzs[a:b], np.float64), np.asarray(its[a:b], np.float64), float(prec))
        rows_i.append(np.full(len(ids), i, np.int32)); cols.append(ids); vals.append(ws)
    rows_i = np.concatenate(rows_i); cols = np.concatenate(cols); vals = np.concatenate(vals)
    uniq, inv, df = np.unique(cols, return_inverse=True, return_counts=True)
    print(f'  s2v library: {len(meta)} spectra, {len(uniq)} words before df filter ({time.time() - t:.0f}s)', flush=True)
    ok_w = df >= min_df
    remap = -np.ones(len(uniq), np.int64); remap[ok_w] = np.arange(ok_w.sum())
    cj = remap[inv]; m = cj >= 0
    X = sparse.csr_matrix((vals[m], (rows_i[m], cj[m])), shape=(len(meta), int(ok_w.sum())), dtype=np.float32)
    X.sum_duplicates()
    idf = np.log(len(meta) / np.maximum(np.bincount(X.indices, minlength=X.shape[1]), 1)).astype(np.float32)
    X = X.multiply(idf).tocsr()
    nrm = np.sqrt(X.multiply(X).sum(1)).A1 + 1e-9
    X = sparse.diags(1 / nrm) @ X
    svd = TruncatedSVD(n_components=n_comp, n_iter=4, random_state=seed)
    E = svd.fit_transform(X).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    vocab = uniq[ok_w]
    print(f'  s2v SVD: {X.shape} nnz {X.nnz}, explained {svd.explained_variance_ratio_.sum():.3f} ({time.time() - t:.0f}s)',
          flush=True)
    return dict(E=E, meta=meta, vocab=vocab, idf=idf, comp=svd.components_.astype(np.float32))


def embed_spectra(spectra: pd.DataFrame, emb):
    vocab, idf, comp = emb['vocab'], emb['idf'], emb['comp']
    out = np.zeros((len(spectra), comp.shape[0]), np.float32)
    for i, (mz, it, prec) in enumerate(zip(spectra.mz, spectra.it, spectra.prec)):
        ids, ws = _words(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec))
        j = np.searchsorted(vocab, ids)
        j = np.clip(j, 0, len(vocab) - 1)
        ok = vocab[j] == ids
        if not ok.any():
            continue
        v = np.zeros(len(vocab), np.float32)
        np.add.at(v, j[ok], ws[ok])
        v *= idf
        v /= np.linalg.norm(v) + 1e-9
        e = comp @ v
        out[i] = e / (np.linalg.norm(e) + 1e-9)
    return out


def compute(q: pd.DataFrame, c_sig: pd.DataFrame, spectra: pd.DataFrame, workers: int = 6, top_struct=10) -> pd.DataFrame:
    import signals_fp as sp
    t = time.time()
    emb = build_embedding()
    E, meta = emb['E'], emb['meta']
    ts = pd.read_parquet(AUX / 'train_structs.parquet', columns=['sid', 'inchikey14', 'smiles'])
    st = pd.read_parquet(AUX / 'structures.parquet', columns=['inchikey14', 'identity_group']).drop_duplicates('inchikey14')
    grp_of_sid = ts.set_index('sid').inchikey14.map(st.set_index('inchikey14').identity_group)
    lgrp = grp_of_sid.reindex(meta.sid.values).fillna(-1).astype(np.int64).values
    llib = meta.lib.values.astype(np.int64); lmode = meta['mode'].values; lnm = meta.nm.values; lsid = meta.sid.values
    QE = embed_spectra(spectra, emb)
    print(f'  s2v query embeddings ({time.time() - t:.0f}s)', flush=True)
    qi = q.set_index('qid')
    from casmi import chem
    # per-polarity library sorted by neutral mass: the +-200 Da window is a contiguous slice (no fancy-index copies)
    by_mode = {}
    for md_ in (1, -1):
        ii = np.flatnonzero(lmode == md_)
        o = ii[np.argsort(lnm[ii], kind='mergesort')]
        by_mode[md_] = (lnm[o], np.ascontiguousarray(E[o]), lgrp[o], llib[o], lsid[o])
    del E
    emb['E'] = None
    nbr = {}
    for qid, g in spectra.groupby('qid'):
        if qid not in qi.index:
            continue
        info = qi.loc[qid]
        target = float(info.target) if np.isfinite(info.target) else float(np.nanmedian(
            chem.neutral_mass(g.prec.values, g.adduct.values)))
        grp, s1, qlib = int(info.grp), info.scenario == 'S1', int(info.qlib) if info.scenario == 'S1' else -1
        best = {}
        for ridx in g.index:
            e = QE[spectra.index.get_loc(ridx)]
            if not e.any():
                continue
            md = 1 if str(spectra.at[ridx, 'mode']).startswith(('p', '+', '1')) else -1
            nm_s, E_s, g_s, lib_s, sid_s = by_mode[md]
            a = np.searchsorted(nm_s, target - 200.0, 'left'); b = np.searchsorted(nm_s, target + 200.0, 'right')
            if b <= a:
                continue
            sims = E_s[a:b] @ e
            ex = g_s[a:b] == grp
            if s1:
                ex &= lib_s[a:b] == qlib
            sims[ex] = -np.inf
            k = min(50, b - a)
            top = np.argpartition(-sims, k - 1)[:k]
            for j in top:
                v = float(sims[j])
                if not np.isfinite(v):
                    continue
                s_ = int(sid_s[a + j])
                if v > best.get(s_, -1):
                    best[s_] = v
        if best:
            items = sorted(best.items(), key=lambda x: -x[1])[:top_struct]
            nbr[qid] = items
    print(f'  s2v neighbours for {len(nbr)} queries ({time.time() - t:.0f}s)', flush=True)
    # signals
    bits = str(AUX / 'fp_bits.npy'); nbits = len(np.load(bits))
    nb_sids = sorted({s for v in nbr.values() for s, _ in v})
    nb_smiles = ts.set_index('sid').smiles.reindex(nb_sids).values
    okm = pd.notna(nb_smiles)
    nb_sids = [s for s, o in zip(nb_sids, okm) if o]
    fp_nb, ok_nb = sp.fingerprints(list(nb_smiles[okm]), bits, str(SIGCACHE), workers=workers)
    uniq = pd.unique(c_sig.smiles.values)
    fp_c, ok_c = sp.fingerprints(list(uniq), bits, str(SIGCACHE), workers=workers)
    nb_row = pd.Series(np.arange(len(nb_sids)), index=nb_sids)
    c_row = pd.Series(np.arange(len(uniq)), index=uniq)
    out = np.full((len(c_sig), 2), np.nan)
    cpos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    for qid, g in c_sig.groupby('qid', sort=False):
        items = [(s, v) for s, v in nbr.get(qid, []) if s in nb_row.index]
        if not items:
            continue
        sids = np.array([s for s, _ in items]); sims = np.array([max(v, 0.0) for _, v in items])
        ia = nb_row.reindex(sids).values
        Fa = np.unpackbits(fp_nb[ia], axis=1)[:, :nbits].astype(np.float32)
        ic = c_row.reindex(g.smiles.values).values
        Fc = np.unpackbits(fp_c[ic], axis=1)[:, :nbits].astype(np.float32)
        inter = Fc @ Fa.T
        tan = inter / np.maximum(Fc.sum(1)[:, None] + Fa.sum(1)[None, :] - inter, 1e-9)
        self_m = g.train_sid.values[:, None] == sids[None, :]
        w = (sims[None, :] ** 2) * (~self_m)
        rows = cpos.reindex(g.index).values
        out[rows, 0] = (w * tan).sum(1) / np.maximum(w.sum(1), 1e-12)
        out[rows, 1] = np.max(np.where(self_m, 0.0, sims[None, :] * tan), axis=1)
    print(f'  s2v signals done ({time.time() - t:.0f}s)', flush=True)
    return pd.DataFrame(out, index=c_sig.index, columns=['s2v_tan', 's2v_max'])

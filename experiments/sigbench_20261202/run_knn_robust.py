"""K01 robustness (sigbench_20261202, 3-dic-2026; fixed in PROTOCOL Enmienda 2 before seeing full results).

Recomputes the K01 neighbour signal from data/signals/knn_detail.parquet (top-10 neighbours per candidate row:
Tanimoto and spectral similarity s) under variants, and evaluates each in ISO and ISO+r with the bench criterion:
  x95 / x90   neighbours with Tanimoto >= 0.95 / 0.90 removed (near-duplicates of the answer, e.g. salts,
              tautomers or stereo variants in another identity group)
  w2 / w8     Tanimoto^2 / Tanimoto^8 weights instead of ^4
  top3        only the 3 closest neighbours
  resid       kn_w4 minus its within-query linear prediction from kn_ntan and kn_n5 (library proximity removed)
  null        s replaced by the similarity of the same neighbour rank for a random other candidate of the same
              query (keeps the proximity structure, breaks the candidate-spectrum link)
  xs90        neighbours whose spectrum is near-identical to the query (s >= 0.9) removed: guards against the same
              deposited spectrum annotated as a different structure in another library
  xP          neighbours that belong to any P-panel identity group removed (no Enveda NP-example siblings; the
              real test keeps them as labelled references, so this is a stricter-than-real check, like SX)
  xiso        neighbours with the query's mass (|m - target| < 0.01 Da: same-formula isomers, possibly
              mis-annotated duplicates) removed
ISO+r-train: the same lists restricted to candidates that are train-library structures (train_sid >= 0). Every bench
answer is a train structure while many decoys come from COCONUT, so a signal that merely favours library-like
structures (the np_likeness lesson) would lose its gain here. Signals: kn_w4, xiso and the proximity controls.
TOP view (full top-30 of the inflated base, includes the S1 class-1 simulations): kn_w4, xiso, xs90, x95. In S1 the
answer keeps its spectra in other libraries, so a decoy whose neighbour IS the answer gets a near-perfect match; xiso
(no same-mass neighbours) is the deployable variant because the real test cannot exclude the unknown answer group.
Outputs: results/knn_robust/robust.csv, run metrics.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(HERE / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import iso_mask, topk_mask  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'knn_robust'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'
SEED = int(os.environ.get('CASMI_SEED', 0))


def agg(D, wpow=4, tmax=None, top=None, smax=None, xiso=False, xp=False):
    d = D
    if xp:
        d = d[~d.pgrp]
    if tmax is not None:
        d = d[d.tan < tmax]
    if smax is not None:
        d = d[d.s < smax]
    if xiso:
        d = d[~d.iso]
    if top is not None:
        d = d.sort_values(['qid', 'pid', 'rank']).groupby(['qid', 'pid']).head(top)
    w = d.tan.values ** wpow
    g = pd.DataFrame({'qid': d.qid.values, 'pid': d.pid.values, 'ws': w * d.s.values, 'w': w})
    a = g.groupby(['qid', 'pid'])[['ws', 'w']].sum()
    return (a.ws / a.w.where(a.w > 0)).rename('v')


def resid(qid, y, X):
    out = np.full(len(y), np.nan)
    df = pd.DataFrame({'qid': qid, 'y': y})
    for j in range(X.shape[1]):
        df[f'x{j}'] = X[:, j]
    for _, g in df.groupby('qid'):
        ok = g.y.notna() & g[[f'x{j}' for j in range(X.shape[1])]].notna().all(1)
        if ok.sum() < 4:
            continue
        A = np.column_stack([np.ones(ok.sum())] + [g.loc[ok, f'x{j}'].values for j in range(X.shape[1])])
        coef, *_ = np.linalg.lstsq(A, g.loc[ok, 'y'].values, rcond=None)
        out[g.index[ok]] = g.loc[ok, 'y'].values - A @ coef
    return out


def main():
    t0 = time.time()
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    bases = {'ISO': np.load(Path(B.CACHE) / 'base_iso.npy'), 'ISO+r': np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')}
    D = pd.read_parquet(SIG / 'knn_detail.parquet')
    ts = pd.read_parquet(HERE / 'data' / 'aux' / 'train_structs.parquet', columns=['sid', 'mass'])
    tgt = q.set_index('qid').target
    st = pd.read_parquet(HERE / 'data' / 'aux' / 'structures.parquet', columns=['inchikey14', 'identity_group'])
    ts2 = pd.read_parquet(HERE / 'data' / 'aux' / 'train_structs.parquet', columns=['sid', 'inchikey14'])
    g_of_sid = ts2.set_index('sid').inchikey14.map(st.drop_duplicates('inchikey14').set_index('inchikey14').identity_group)
    pgrps = set(q.loc[q.panel == 'P', 'grp'].astype(int))
    D['pgrp'] = g_of_sid.reindex(D.sid.values).isin(pgrps).values
    D['iso'] = np.abs(ts.set_index('sid').mass.reindex(D.sid.values).values - tgt.reindex(D.qid.values).values) < 0.01
    K = pd.read_parquet(SIG / 'knn.parquet')
    kn = K.reindex(c.index[mi]).reset_index(drop=True)
    key = pd.MultiIndex.from_arrays([c_iso.qid.values, c_iso.pid.values])
    rng = np.random.default_rng(SEED)
    # null: shuffle the candidate -> neighbour-similarity link within query, keep each row's Tanimoto profile
    Dn = D.copy()
    Dn['s'] = Dn.groupby(['qid', 'rank']).s.transform(lambda x: rng.permutation(x.values))
    variants = {
        'kn_w4': agg(D), 'x95': agg(D, tmax=0.95), 'x90': agg(D, tmax=0.90), 'w2': agg(D, wpow=2),
        'w8': agg(D, wpow=8), 'top3': agg(D, top=3), 'null': agg(Dn), 'xs90': agg(D, smax=0.9),
        'xiso': agg(D, xiso=True), 'xP': agg(D, xp=True),
    }
    sigs = {k: v.reindex(key).values for k, v in variants.items()}
    mt = topk_mask(c, np.load(Path(B.CACHE) / 'base.npy'), 30)
    # variants for every signal row (top-30 | iso), saved as family 'knnx' for the rank-only layer simulation
    rows_sig = mt | mi
    key_sig = pd.MultiIndex.from_arrays([c.qid.values[rows_sig], c.pid.values[rows_sig]])
    X = pd.DataFrame({f'kx_{k}': variants[k].reindex(key_sig).values for k in variants if k != 'null'},
                     index=c.index[rows_sig])
    X.to_parquet(SIG / 'knnx.parquet')
    c_top = c.loc[mt].reset_index(drop=True)
    base_top = np.load(Path(B.CACHE) / 'base.npy')[mt]
    key_top = pd.MultiIndex.from_arrays([c_top.qid.values, c_top.pid.values])
    sigs_top = {k: variants[k].reindex(key_top).values for k in ('kn_w4', 'xiso', 'xs90', 'x95')}
    assert np.allclose(np.nan_to_num(sigs['kn_w4']), np.nan_to_num(kn.kn_w4.values), atol=1e-9), 'detail != signal'
    sigs['resid'] = resid(c_iso.qid.values, kn.kn_w4.values, kn[['kn_ntan', 'kn_n5']].values)
    share = {f'tan>={x}': float((D.groupby(['qid', 'pid']).tan.max() >= x).mean()) for x in (0.9, 0.95, 0.99)}
    tr = c_iso[c_iso.is_truth][['qid', 'pid']]
    dtr = D.merge(tr, on=['qid', 'pid'])
    share.update({f'truth tan>={x}': float((dtr.groupby(['qid', 'pid']).tan.max() >= x).mean()) for x in (0.9, 0.95, 0.99)})
    share['nb Pgrp share'] = float(D.pgrp.mean()); share['truth nb Pgrp share'] = float(dtr.pgrp.mean())
    share['nb iso share'] = float(D.iso.mean()); share['truth nb iso share'] = float(dtr.iso.mean())
    share['nb s>=0.9'] = float((D.s >= 0.9).mean()); share['truth nb s>=0.9'] = float((dtr.s >= 0.9).mean())
    print('neighbour Tanimoto shares', {k: round(v, 4) for k, v in share.items()}, flush=True)
    rows = []
    sigs['kn_ntan'] = kn.kn_ntan.values
    sigs['kn_n5'] = kn.kn_n5.values
    for view, b in bases.items():
        for name, s in sigs.items():
            res = B.evaluate(f'knnrob_{view}_{name}', q_iso, c_iso, b, s, out_dir=str(OUT))
            print(f'[{view}] {name}: ' + B.short(res), flush=True)
            for r in res['blend_delta']:
                rows.append(dict(view=view, name=name, lam_F=res['lam_F'], sf_auc=res['sf_auc']['auc'], **r))
    trn = c_iso.train_sid.values >= 0
    print('ISO+r-train: truth rows train', float(trn[c_iso.is_truth.values].mean()), 'candidates kept', float(trn.mean()),
          flush=True)
    n_tr = pd.Series(trn).groupby(c_iso.qid.values).transform('sum').values
    pos_tr = np.flatnonzero(trn & (n_tr >= 2))
    c_tr = c_iso.iloc[pos_tr].reset_index(drop=True)
    q_tr = q_iso[q_iso.qid.isin(set(c_tr.qid))]
    b_tr = bases['ISO+r'][pos_tr]
    for name, s_ in [('kn_w4', sigs['kn_w4']), ('xiso', sigs['xiso']), ('kn_ntan', kn.kn_ntan.values),
                     ('kn_n5', kn.kn_n5.values)]:
        res = B.evaluate(f'knnrob_ISOtrain_{name}', q_tr, c_tr, b_tr, np.asarray(s_)[pos_tr], out_dir=str(OUT))
        print(f'[ISO+r-train] {name}: ' + B.short(res), flush=True)
        for r in res['blend_delta']:
            rows.append(dict(view='ISO+r-train', name=name, lam_F=res['lam_F'], sf_auc=res['sf_auc']['auc'], **r))
    for name, s_ in sigs_top.items():
        res = B.evaluate(f'knnrob_TOP_{name}', q, c_top, base_top, s_, out_dir=str(OUT))
        print(f'[TOP] {name}: ' + B.short(res), flush=True)
        for r in res['blend_delta']:
            rows.append(dict(view='TOP', name=name, lam_F=res['lam_F'], sf_auc=res['sf_auc']['auc'], **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'robust.csv', index=False)
    json.dump({'shares': share, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

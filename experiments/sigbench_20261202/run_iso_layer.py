"""Deployable isomer layer (sigbench_20261202, 3-dic-2026, Enmienda 9).

The 0.520's cell 36 re-sorts same-formula groups inside the top 25 by z(1/(i+1)) + sum_k lam_k z(score_k)
(gl_fuse.rerank_multi; ICE and GL with lam 0.5 each) and puts the members back into the same slots. Bench analogue
for the F03 signal: an isomer ranker IR (LightGBM lambdarank trained only on same-formula groups = ISO rows of S2)
used as one more re-scorer of that layer over a base order. Only the truth-formula group can move the truth (other
groups keep their slots), so IR is predicted on the truth-formula rows of every query (fold-safe: F by identity
fold, P by the all-F model), S1 queries included (class-1 simulation, never used for training).
  IR0  engine features without the 12 library features + fr_pub + RDKit NP-likeness (= ISO+r)
  IR2  IR0 + BUN2 (bt_llr, bt_nb, btml_nb, fr_llr, fr_prec1, kn_w4, kn_max, kx_xiso)
Base orders: A = full base with library features (cache/base.npy; inflated in S2), B = full base without the 12
library features (cache/base_full_nolib.npy, new). Layer: top 25, z(1/pos) + lam z(IR) (z with ddof 1 inside the
group, as gl_fuse._z), ties by current position.
Rule fixed before running (primary lam 0.5, the ICE/GL weight): the IR2 layer is deployable if on BOTH bases it beats
no layer with ALL IC95 > 0 and no panel/scenario (PS1, PS2, F1S2, F2S2, F2S1) below -0.002, and the bundle increment
(IR2 layer - IR0 layer) has ALL delta > 0 on both bases with IC95 > 0 on at least one. lam 0.25/1/2/inf descriptive.
Null control: Gaussian scores instead of IR (3 seeds). Contract: IR predictions on the ISO rows reproduce the cached
ISO+r / ISO+r+BUN2 OOF scores.
Outputs: results/iso_layer/iso_layer.csv, results/iso_layer/ir_scores.parquet, run metrics.json.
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
from run_wave1 import iso_mask, LIB_FEATS  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'
TOPN = 25
KEYS = ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']


def fit_predict(q, c, X, train_mask, pred_mask, seeds=(0, 1), rounds=400):
    """Same protocol as bench.base_scores, but trained on train_mask rows and predicted on pred_mask rows."""
    qinfo = q.set_index('qid')
    panel = qinfo.panel.reindex(c.qid.values).values
    fold = qinfo.grp_fold.reindex(c.qid.values).values
    y = c.is_truth.values.astype(np.int32)
    g = c.qid.values
    out = np.full(len(c), np.nan)
    isF = panel != 'P'
    for k in range(5):
        tr = train_mask & isF & (fold != k)
        te = pred_mask & isF & (fold == k)
        out[te] = np.mean([B.fit_rank(X[tr], y[tr], g[tr], seed=s, rounds=rounds).predict(X[te]) for s in seeds], 0)
    tr = train_mask & isF
    te = pred_mask & (panel == 'P')
    out[te] = np.mean([B.fit_rank(X[tr], y[tr], g[tr], seed=s, rounds=rounds).predict(X[te]) for s in seeds], 0)
    return out


def positions(qid, score):
    return pd.Series(score).fillna(-1e18).groupby(qid).rank(ascending=False, method='first').values.astype(int)


def rr_from_pos(qid, pos, truth, all_qids):
    t = pd.Series(pos[truth], index=qid[truth]).groupby(level=0).min()
    rr = (1.0 / t).where(t <= TOPN, 0.0)
    return rr.reindex(all_qids).fillna(0.0)


def zgroup(gid, x):
    s = pd.Series(x, dtype='float64')
    g = s.groupby(gid)
    mu = g.transform('mean')
    sd = g.transform('std')          # ddof 1, NaN for n < 2
    z = (s - mu) / sd
    return z.where(np.isfinite(z), 0.0).values


def layer_rr(qid, pos, grp, truth, ir, lam, all_qids):
    """rerank_multi on the truth-formula group inside the top 25; returns RR per query."""
    m = grp & (pos <= TOPN)
    d = pd.DataFrame({'qid': qid[m], 'pos': pos[m], 't': truth[m], 'ir': ir[m]})
    n = d.groupby('qid').pos.transform('size').values
    zb = zgroup(d.qid.values, 1.0 / d.pos.values)
    zi = zgroup(d.qid.values, d.ir.values) if np.isfinite(lam) else None      # missing -> z 0 (gl_fuse._z)
    fused = zb + lam * zi if zi is not None else zgroup(d.qid.values, d.ir.values) + 1e-9 * zb
    fused = np.where(n >= 2, fused, 0.0)
    d['f'] = fused
    d = d.sort_values(['qid', 'f', 'pos'], ascending=[True, False, True], kind='mergesort')
    d['k'] = d.groupby('qid').cumcount().values
    slots = d.sort_values(['qid', 'pos'], kind='mergesort')[['qid', 'pos']].copy()
    slots['k'] = slots.groupby('qid').cumcount().values
    d = d.merge(slots.rename(columns={'pos': 'new_pos'}), on=['qid', 'k'], how='left')
    newpos = pos.copy()
    idx = np.flatnonzero(m)
    # map back: rows of d are the masked rows reordered; use (qid, pos) as a key (pos is unique inside a query)
    key = pd.Series(d.new_pos.values, index=pd.MultiIndex.from_arrays([d.qid.values, d.pos.values]))
    newpos[idx] = key.reindex(pd.MultiIndex.from_arrays([qid[idx], pos[idx]])).values
    return rr_from_pos(qid, newpos, truth, all_qids)


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    cols = BUNDLES['BUN2']
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col in set(cols) | {'fr_pub'} and col not in S]])
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    qid = c.qid.values
    truth = c.is_truth.values.astype(bool)
    allq = q.qid.values
    mi = iso_mask(q, c)
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    print(f'rows {len(c)}, ISO train rows {mi.sum()}, truth-formula rows {grp.sum()}', flush=True)
    X0 = np.column_stack([c[feats_nolib].values.astype(np.float32), S['fr_pub'].values.astype(np.float32),
                          c.np_likeness.values.astype(np.float32)])
    X2 = np.column_stack([X0, S[cols].values.astype(np.float32)])
    contract = {}
    ir = {}
    for name, X, cache in [('IR0', X0, 'base_isopub_rdkit'), ('IR2', X2, 'base_isor_bun2')]:
        t1 = time.time()
        ir[name] = fit_predict(q, c, X, mi, grp | mi)
        ref = np.load(Path(B.CACHE) / f'{cache}.npy')
        diff = np.abs(ir[name][mi] - ref)
        contract[name] = dict(max_abs_diff_vs_cache=float(np.nanmax(diff)), n_nan=int(np.isnan(ir[name][grp]).sum()))
        print(f'[IR] {name} ({time.time() - t1:.0f}s) contract {contract[name]}', flush=True)
    pd.DataFrame({'qid': qid, 'pid': c.pid.values, 'grp': grp, 'IR0': ir['IR0'], 'IR2': ir['IR2']})[grp].to_parquet(
        OUT / 'ir_scores.parquet', index=False)
    t1 = time.time()
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'),
             'B': B.base_scores(q, c, feats_nolib, tag='base_full_nolib')}
    print(f'[BASE] full nolib ready ({time.time() - t1:.0f}s)', flush=True)
    rows = []
    for bname, bs in bases.items():
        pos = positions(qid, bs)
        rr0 = rr_from_pos(qid, pos, truth, allq)
        chk = B.rr_per_query(qid, bs, truth, all_qids=allq)
        contract[f'rr_check_{bname}'] = int((np.abs(chk.values - rr0.values) > 1e-12).sum())
        mt = B.paired_delta(q, rr0, rr0)
        print(f'[BASE {bname}] MRR ' + ' | '.join(f"{r['panel']}{r['scenario']} {r['mrr_a']:.4f}"
                                                  for r in mt.to_dict('records')), flush=True)
        lay = {}
        for irn in ['IR0', 'IR2']:
            for lam in [0.25, 0.5, 1.0, 2.0, np.inf]:
                lay[(irn, lam)] = layer_rr(qid, pos, grp, truth, ir[irn], lam, allq)
                d = B.paired_delta(q, rr0, lay[(irn, lam)])
                print(f'[{bname}] {irn} lam {lam} vs no layer ' + fmt(d, KEYS), flush=True)
                for r in d.to_dict('records'):
                    rows.append(dict(base=bname, test=f'{irn}_lam{lam}_vs_none', **r))
        for lam in [0.25, 0.5, 1.0, 2.0, np.inf]:
            d = B.paired_delta(q, lay[('IR0', lam)], lay[('IR2', lam)])
            print(f'[{bname}] BUN increment (IR2 - IR0) lam {lam} ' + fmt(d, KEYS), flush=True)
            for r in d.to_dict('records'):
                rows.append(dict(base=bname, test=f'IR2_minus_IR0_lam{lam}', **r))
        for s in range(3):
            noise = np.random.default_rng(s).standard_normal(len(c))
            d = B.paired_delta(q, rr0, layer_rr(qid, pos, grp, truth, noise, 0.5, allq))
            print(f'[{bname}] null gaussian seed {s} lam 0.5 ' + fmt(d, KEYS), flush=True)
            for r in d.to_dict('records'):
                rows.append(dict(base=bname, test=f'null{s}_lam0.5_vs_none', **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'iso_layer.csv', index=False)
    # pre-registered rule (lam 0.5)
    dd = {(r['base'], r['test'], r['panel'] + r['scenario']): r for r in T.to_dict('records')}
    ok = {}
    for bname in bases:
        v = {k: dd[(bname, 'IR2_lam0.5_vs_none', k)] for k in KEYS if (bname, 'IR2_lam0.5_vs_none', k) in dd}
        inc = dd[(bname, 'IR2_minus_IR0_lam0.5', 'ALL')]
        ok[bname] = dict(layer_all_ci=bool(v['ALL']['lo'] > 0),
                         no_panel_loss=bool(all(v[k]['delta'] >= -0.002 for k in KEYS[:-1] if k in v)),
                         inc_all_pos=bool(inc['delta'] > 0), inc_all_ci=bool(inc['lo'] > 0))
    deploy = (all(o['layer_all_ci'] and o['no_panel_loss'] and o['inc_all_pos'] for o in ok.values())
              and any(o['inc_all_ci'] for o in ok.values()))
    res = dict(seconds=time.time() - t0, contract=contract, rule=ok, deployable=bool(deploy))
    json.dump(res, open(OUT / 'rule.json', 'w'), indent=1)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1)
    print('RULE', json.dumps(ok), 'deployable', deploy, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

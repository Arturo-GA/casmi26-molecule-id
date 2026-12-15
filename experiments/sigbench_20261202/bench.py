"""Local evaluation harness for sigbench_20261202.

Loads the Kaggle bench (queries, candidates with the public v4g features, logits, analogs, spectra),
builds the honest base ranker (LightGBM lambdarank, grouped CV by identity fold on F1+F2, applied to P),
and scores new candidate-level signals:
  * standalone MRR@25 and same-formula pairwise AUC (truth vs same-formula decoys),
  * hard-decoy AUC (decoys the base ranks above the truth),
  * incremental value: z(base) + lam * z(signal), lam picked by nested CV on F panels, and a small
    second-stage LightGBM on the base top-K with and without the signal,
  * paired bootstrap CI of the MRR change per panel/scenario, rescues vs losses.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.environ.get('SIGBENCH_DIR', os.path.join(HERE, 'data', 'bench'))
CACHE = os.path.join(HERE, 'cache')
os.makedirs(CACHE, exist_ok=True)

DROP_ALWAYS = ['xs_max', 'xs_mean', 'xs_merged', 'xs_gap', 'xs_rank', 'xs_z', 'xs_top', 'xs_grp_gap',
               'is_gen', 'gen_parent_sim', 'gen_steps', 'gen_parent_tan', 'n_gen', 'gen_rank_fz']
META = ['qid', 'pid', 'key', 'formula', 'smiles', 'cmass', 'train_sid', 'is_truth']
LGB_PARAMS = dict(objective='lambdarank', metric='None', learning_rate=0.05, num_leaves=31, min_data_in_leaf=40,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  lambdarank_truncation_level=30, label_gain=[0, 1], verbose=-1, num_threads=6)


# ----------------------------------------------------------------------------------------- data
def load(bench_dir: str = BENCH):
    q = pd.read_parquet(f'{bench_dir}/queries.parquet')
    c = pd.read_parquet(f'{bench_dir}/cands.parquet')
    c = c.sort_values(['qid', 'pid'], kind='mergesort').reset_index(drop=True)
    feats = [f for f in c.columns if f not in META and f not in DROP_ALWAYS]
    return q, c, feats


def group_sizes(g: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return np.diff(np.r_[starts, len(g)])


def rr_per_query(qid: np.ndarray, score: np.ndarray, truth: np.ndarray, k: int = 25,
                 all_qids: Optional[np.ndarray] = None) -> pd.Series:
    """Reciprocal rank of the first truth row per query (ties broken pessimistically)."""
    df = pd.DataFrame({'qid': qid, 's': score, 't': truth})
    df['s'] = df['s'].fillna(-1e18)
    tmax = df[df.t].groupby('qid').s.max()
    df = df.join(tmax.rename('ts'), on='qid')
    better = (df.s > df.ts) | ((df.s == df.ts) & ~df.t)   # pessimistic ties
    rank = better.groupby(df.qid).sum() + 1
    rank = rank.reindex(tmax.index)
    rr = (1.0 / rank).where(rank <= k, 0.0)
    if all_qids is not None:
        rr = rr.reindex(all_qids).fillna(0.0)
    return rr


def zscore_within(qid: np.ndarray, x: np.ndarray) -> np.ndarray:
    s = pd.Series(x, dtype='float64')
    g = s.groupby(qid)
    mu = g.transform('mean'); sd = g.transform('std').fillna(0.0)
    z = (s - mu) / sd.where(sd > 1e-12, 1.0)
    return z.fillna(0.0).values


def same_formula_auc(c: pd.DataFrame, sig: np.ndarray, hard_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Macro AUC of truth vs same-formula decoys (ties 0.5). hard_mask restricts decoys."""
    df = pd.DataFrame({'qid': c.qid.values, 'f': c.formula.values, 't': c.is_truth.values, 's': sig})
    if hard_mask is not None:
        df['h'] = hard_mask
    tr = df[df.t].drop_duplicates('qid').set_index('qid')
    aucs = []
    for qid, sub in df[df.qid.isin(tr.index)].groupby('qid', sort=False):
        f = tr.at[qid, 'f']; st = tr.at[qid, 's']
        d = sub[(~sub.t) & (sub.f == f)]
        if hard_mask is not None:
            d = d[d.h]
        if len(d) == 0 or not np.isfinite(st):
            continue
        ds = d.s.values
        ds = ds[np.isfinite(ds)]
        if len(ds) == 0:
            continue
        aucs.append(((st > ds).sum() + 0.5 * (st == ds).sum()) / len(ds))
    return dict(auc=float(np.mean(aucs)) if aucs else float('nan'), n=len(aucs))


# ----------------------------------------------------------------------------------------- base
@dataclass
class Base:
    score: np.ndarray            # base score per candidate row (OOF for F, F-trained for P)
    feats: List[str]


def fit_rank(X, y, g, seed=0, rounds=400, params=None):
    import lightgbm as lgb
    p = dict(LGB_PARAMS); p.update(params or {}); p['seed'] = seed
    p['bagging_seed'] = seed; p['feature_fraction_seed'] = seed
    ds = lgb.Dataset(X, label=y.astype(np.float32), group=group_sizes(g), free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=rounds)


def base_scores(q: pd.DataFrame, c: pd.DataFrame, feats: Sequence[str], seeds=(0, 1), rounds=400,
                extra: Optional[np.ndarray] = None, extra_names: Sequence[str] = (), tag='base') -> np.ndarray:
    """OOF lambdarank scores: F queries by identity fold (train on other folds of F), P by all F."""
    path = os.path.join(CACHE, f'{tag}.npy')
    if extra is None and os.path.exists(path):
        return np.load(path)
    qinfo = q.set_index('qid')
    panel = qinfo.panel.reindex(c.qid.values).values
    fold = qinfo.grp_fold.reindex(c.qid.values).values
    X = c[list(feats)].values.astype(np.float32)
    if extra is not None:
        X = np.column_stack([X, extra.astype(np.float32)])
    y = c.is_truth.values.astype(np.int32)
    g = c.qid.values
    out = np.zeros(len(c), np.float64)
    isF = panel != 'P'
    for k in range(5):
        tr = isF & (fold != k); te = isF & (fold == k)
        out[te] = np.mean([fit_rank(X[tr], y[tr], g[tr], seed=s, rounds=rounds).predict(X[te]) for s in seeds], 0)
    isP = panel == 'P'
    if isP.any():
        out[isP] = np.mean([fit_rank(X[isF], y[isF], g[isF], seed=s, rounds=rounds).predict(X[isP]) for s in seeds], 0)
    if extra is None:
        np.save(path, out)
    return out


# ----------------------------------------------------------------------------------------- reports
def mrr_table(q: pd.DataFrame, c: pd.DataFrame, score: np.ndarray, k=25) -> pd.DataFrame:
    rr = rr_per_query(c.qid.values, score, c.is_truth.values, k, all_qids=q.qid.values)
    d = q[['qid', 'panel', 'scenario']].copy(); d['rr'] = rr.values
    t = d.groupby(['panel', 'scenario']).rr.agg(['mean', 'size']).rename(columns={'mean': 'mrr', 'size': 'n'})
    t.loc[('ALL', ''), :] = [d.rr.mean(), len(d)]
    return t


def paired_delta(q: pd.DataFrame, rr_a: pd.Series, rr_b: pd.Series, n_boot=2000, seed=0) -> pd.DataFrame:
    """MRR(b) - MRR(a) per panel/scenario with bootstrap CI over molecules, rescues and losses."""
    rng = np.random.default_rng(seed)
    d = q[['qid', 'panel', 'scenario']].copy()
    d['a'] = rr_a.reindex(d.qid).values; d['b'] = rr_b.reindex(d.qid).values
    rows = []
    for key, sub in list(d.groupby(['panel', 'scenario'])) + [(('ALL', ''), d)]:
        diff = (sub.b - sub.a).values
        if len(diff) == 0:
            continue
        bs = rng.choice(diff, (n_boot, len(diff))).mean(1)
        rows.append(dict(panel=key[0], scenario=key[1], n=len(diff), mrr_a=sub.a.mean(), mrr_b=sub.b.mean(),
                         delta=diff.mean(), lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975),
                         rescues=int((diff > 1e-9).sum()), losses=int((diff < -1e-9).sum()),
                         top1_gain=int(((sub.b == 1) & (sub.a < 1)).sum()), top1_loss=int(((sub.a == 1) & (sub.b < 1)).sum())))
    return pd.DataFrame(rows)


def blend_eval(q: pd.DataFrame, c: pd.DataFrame, base: np.ndarray, sig: np.ndarray,
               lams=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5), fill=None, sig_scale='query') -> Dict:
    """z(base) + lam*z(sig); lam chosen on F panels by fold (nested), P uses lam chosen on all F.
    sig_scale='global' divides the signal by its global SD instead of z-scoring it inside each query, so
    query-level evidence strength (e.g. an adduct-dissociation ratio times a candidate property) is kept."""
    s = np.asarray(sig, np.float64).copy()
    if fill is None:
        fill = np.nanmedian(s) if np.isfinite(s).any() else 0.0
    s[~np.isfinite(s)] = fill
    zb = zscore_within(c.qid.values, base)
    if sig_scale == 'global':
        zs = (s - np.mean(s)) / max(np.std(s), 1e-12)
    else:
        zs = zscore_within(c.qid.values, s)
    qinfo = q.set_index('qid')
    fold_q = qinfo.grp_fold; panel_q = qinfo.panel
    rr_lam = {}
    for lam in lams:
        rr_lam[lam] = rr_per_query(c.qid.values, zb + lam * zs, c.is_truth.values, all_qids=q.qid.values)
    rr_lam_neg = {}
    for lam in lams[1:]:
        rr_lam_neg[-lam] = rr_per_query(c.qid.values, zb - lam * zs, c.is_truth.values, all_qids=q.qid.values)
    allr = {**rr_lam, **rr_lam_neg}
    F = panel_q[panel_q != 'P'].index
    chosen = pd.Series(0.0, index=q.qid.values)
    for k in range(5):
        trq = [i for i in F if fold_q[i] != k]; teq = [i for i in F if fold_q[i] == k]
        best = max(allr, key=lambda l: allr[l].reindex(trq).mean())
        chosen.loc[teq] = best
    bestF = max(allr, key=lambda l: allr[l].reindex(F).mean())
    Pq = panel_q[panel_q == 'P'].index
    chosen.loc[Pq] = bestF
    rr_nested = pd.Series({i: allr[chosen[i]][i] for i in q.qid.values})
    return dict(rr_nested=rr_nested, lam_F=bestF, by_lam={l: float(v.mean()) for l, v in allr.items()},
                by_lam_P={l: float(v.reindex(Pq).mean()) for l, v in allr.items()})


def evaluate(name: str, q, c, base: np.ndarray, sig: np.ndarray, out_dir: Optional[str] = None,
             higher_is_better: Optional[bool] = None, sig_scale: str = 'query') -> Dict:
    """Full report for one signal. sig aligned with c rows (NaN allowed = missing)."""
    sig = np.asarray(sig, np.float64)
    res = dict(name=name, coverage=float(np.isfinite(sig).mean()))
    rr_base = rr_per_query(c.qid.values, base, c.is_truth.values, all_qids=q.qid.values)
    s_fill = np.where(np.isfinite(sig), sig, np.nanmin(sig) - 1 if np.isfinite(sig).any() else 0)
    res['standalone'] = {(f'{k[0]}{k[1]}' if isinstance(k, tuple) else str(k)): v
                         for k, v in mrr_table(q, c, s_fill)['mrr'].round(4).to_dict().items()}
    res['sf_auc'] = same_formula_auc(c, sig)
    hard = np.zeros(len(c), bool)
    tb = pd.Series(base).groupby(c.qid.values).transform(lambda x: x)  # noqa
    tmax = pd.Series(np.where(c.is_truth.values, base, -np.inf)).groupby(c.qid.values).transform('max').values
    hard = base > tmax
    res['hard_auc'] = same_formula_auc(c, sig, hard)
    b = blend_eval(q, c, base, sig, sig_scale=sig_scale)
    res['sig_scale'] = sig_scale
    res['lam_F'] = b['lam_F']; res['by_lam'] = b['by_lam']; res['by_lam_P'] = b['by_lam_P']
    dt = paired_delta(q, rr_base, b['rr_nested'])
    res['blend_delta'] = dt.round(4).to_dict('records')
    zb = zscore_within(c.qid.values, base)
    zs = zscore_within(c.qid.values, s_fill)
    res['corr_with_base'] = float(pd.Series(zb).corr(pd.Series(zs), method='spearman'))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(res, open(os.path.join(out_dir, f'{name}.json'), 'w'), indent=1, default=float)
    return res


def short(res: Dict) -> str:
    d = {r['panel'] + r['scenario']: r for r in res['blend_delta']}
    parts = [f"{res['name']}: cov {res['coverage']:.2f} sfAUC {res['sf_auc']['auc']:.3f} hardAUC {res['hard_auc']['auc']:.3f} "
             f"rho {res['corr_with_base']:.2f} lamF {res['lam_F']}"]
    for k in ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']:
        if k in d:
            r = d[k]
            parts.append(f"{k} {r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] r/l {r['rescues']}/{r['losses']}")
    return ' | '.join(parts)

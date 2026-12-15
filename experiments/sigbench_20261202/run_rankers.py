"""sigbench_20261202 wave 1b: ranker / fusion variants on the ISO view (domain D and C ideas).

Same ISO view as run_wave1.py (S2 queries, answer-formula isomers, library features removed). Each variant
replaces the base ranker (LightGBM lambdarank, identity-fold CV on F, applied to P) and is compared with the
base by paired bootstrap per panel. Ideas:
  D02 softmax cross-entropy listwise loss          -> rank_xendcg objective
  D01 metric-aligned lambdas                       -> lambdarank truncation 5 / gain emphasis on rank 1
  B13 graded relevance (RankNovo)                  -> labels 3 truth, 2 Tanimoto>=0.8, 1 Tanimoto>=0.6 to truth
  D04 isomer hard-negative mining                  -> train only on the 10 hardest decoys per query
  D03 risk-sensitive LTR                           -> query weights favouring queries the base ranks poorly
  C16 community rank average (DREAM5)              -> mean rank of base + main channels
  D08 Bayes-fuse rank LLRs                         -> sum of per-channel rank-bin log-likelihood ratios (fit on F)
  C17 ensemble selection (Caruana)                 -> greedy blend of channel z-scores, weights fit on F folds
  C24 cluster-aware CV                             -> base refit with scaffold folds (diagnostic of optimism)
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
import bench as B  # noqa: E402
from run_wave1 import LIB_FEATS, iso_mask  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'rankers'
OUT.mkdir(parents=True, exist_ok=True)
AUX = HERE / 'data' / 'aux'
SIGCACHE = HERE / 'data' / 'signals'


def cv_scores(q, c, X, y, params=None, rounds=400, seeds=(0, 1), weight=None, train_mask=None):
    """Identity-fold CV on F, P scored by the all-F model (same protocol as bench.base_scores)."""
    import lightgbm as lgb
    qinfo = q.set_index('qid')
    panel = qinfo.panel.reindex(c.qid.values).values
    fold = qinfo.grp_fold.reindex(c.qid.values).values
    g = c.qid.values
    out = np.zeros(len(c))
    isF = panel != 'P'
    tm = np.ones(len(c), bool) if train_mask is None else train_mask

    def fit(tr):
        p = dict(B.LGB_PARAMS); p.update(params or {})
        preds = []
        for s in seeds:
            p['seed'] = s; p['bagging_seed'] = s; p['feature_fraction_seed'] = s
            ds = lgb.Dataset(X[tr], label=y[tr].astype(np.float32), group=B.group_sizes(g[tr]),
                             weight=None if weight is None else weight[tr])
            preds.append(lgb.train(p, ds, num_boost_round=rounds))
        return preds

    for k in range(5):
        tr = isF & (fold != k) & tm; te = isF & (fold == k)
        ms = fit(tr)
        out[te] = np.mean([m.predict(X[te]) for m in ms], 0)
    ms = fit(isF & tm)
    isP = panel == 'P'
    out[isP] = np.mean([m.predict(X[isP]) for m in ms], 0)
    return out


def rank_in_query(qid, s):
    return pd.Series(s).groupby(qid).rank(ascending=False, method='average').values


def main():
    t0 = time.time()
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    c = c.loc[mi].reset_index(drop=True)
    q = q[q.qid.isin(set(c.qid))].copy()
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    X = c[feats_nolib].values.astype(np.float32)
    y = c.is_truth.values.astype(np.int32)
    base = B.base_scores(q, c, feats_nolib, tag='base_iso')
    rr0 = B.rr_per_query(c.qid.values, base, c.is_truth.values, all_qids=q.qid.values)
    res = {}

    def report(name, s):
        rr = B.rr_per_query(c.qid.values, s, c.is_truth.values, all_qids=q.qid.values)
        d = B.paired_delta(q, rr0, rr)
        res[name] = d.round(4).to_dict('records')
        dd = {r['panel'] + r['scenario']: r for r in res[name]}
        print(f"{name:22s} " + ' | '.join(f"{k} {dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] "
                                          f"{dd[k]['rescues']}/{dd[k]['losses']})" for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd),
              flush=True)

    report('base_iso', base)
    # D02 listwise softmax cross-entropy
    report('D02_xendcg', cv_scores(q, c, X, y, params=dict(objective='rank_xendcg')))
    # D01 metric-aligned lambdas
    report('D01_trunc5', cv_scores(q, c, X, y, params=dict(lambdarank_truncation_level=5)))
    # B13 graded relevance by Tanimoto to the truth (selected-bit fingerprints from the signal cache)
    try:
        import signals_fp as sp
        uniq = pd.unique(c.smiles.values)
        fpk, ok = sp.fingerprints(uniq, str(AUX / 'fp_bits.npy'), str(SIGCACHE), workers=6)
        nb = len(np.load(AUX / 'fp_bits.npy'))
        sidx = {s: i for i, s in enumerate(uniq)}
        F = np.unpackbits(fpk, axis=1)[:, :nb].astype(np.float32)
        tan = np.zeros(len(c))
        for qid, g in c.groupby('qid', sort=False):
            ii = np.array([sidx[s] for s in g.smiles.values])
            t = g.is_truth.values
            if not t.any():
                continue
            ft = F[ii[t][0]]; fc = F[ii]
            inter = fc @ ft
            tan[g.index] = inter / np.maximum(fc.sum(1) + ft.sum() - inter, 1e-9)
        yg = np.where(y == 1, 3, np.where(tan >= 0.8, 2, np.where(tan >= 0.6, 1, 0))).astype(np.int32)
        report('B13_graded', cv_scores(q, c, X, yg, params=dict(label_gain=[0, 1, 3, 15])))
    except Exception as e:  # noqa: BLE001
        print('B13 skipped:', repr(e))
    # D04 hard-negative mining: keep truth + 10 hardest decoys (by base OOF score) for training
    hard = pd.Series(np.where(y == 1, np.inf, base)).groupby(c.qid.values).rank(ascending=False, method='first').values <= 11
    report('D04_hardneg', cv_scores(q, c, X, y, train_mask=hard))
    # D03 risk-sensitive: weight queries by (1 - base rr) + 0.5 (needs OOF rr, available for F)
    rrq = rr0.reindex(c.qid.values).values
    w = (1.5 - rrq).astype(np.float32)
    report('D03_risk', cv_scores(q, c, X, y, weight=w))
    # channel scores used by fusion ideas (higher = better)
    ch = {'base': base, 'fz': c.fz.values, 'ap': c.ap.values, 'fr': c.fr_int.values, 'fp_ll': c.fp_ll.values,
          'el': -c.el_sum.values}
    # C16 community rank average
    R = np.column_stack([rank_in_query(c.qid.values, v) for v in ch.values()])
    report('C16_rankavg', -R.mean(1))
    report('C16_rankavg_noBase', -R[:, 1:].mean(1))
    # D08 Bayes-fuse: per-channel LLR of rank bins, fit on F training folds
    qinfo = q.set_index('qid'); panel = qinfo.panel.reindex(c.qid.values).values
    fold = qinfo.grp_fold.reindex(c.qid.values).values
    bins = np.array([1, 2, 3, 5, 10, 20, 50, 1e9])
    Rb = np.digitize(R, bins[:-1], right=True)

    def llr_table(mask):
        tabs = []
        for j in range(R.shape[1]):
            t = np.zeros(len(bins))
            for b in range(len(bins)):
                m = mask & (Rb[:, j] == b)
                pt = (m & (y == 1)).sum() + 0.5; pd_ = (m & (y == 0)).sum() + 0.5
                t[b] = np.log(pt / ((mask & (y == 1)).sum() + 1)) - np.log(pd_ / ((mask & (y == 0)).sum() + 1))
            tabs.append(t)
        return np.array(tabs)
    s_d08 = np.zeros(len(c))
    isF = panel != 'P'
    for k in range(5):
        T = llr_table(isF & (fold != k)); te = isF & (fold == k)
        s_d08[te] = sum(T[j][Rb[te, j]] for j in range(R.shape[1]))
    T = llr_table(isF)
    s_d08[~isF] = sum(T[j][Rb[~isF, j]] for j in range(R.shape[1]))
    report('D08_bayesfuse', s_d08)
    # C17 greedy ensemble selection of channel z-scores (weights picked on F training folds)
    Z = np.column_stack([B.zscore_within(c.qid.values, v) for v in ch.values()])

    def greedy(mask, steps=12):
        wts = np.zeros(Z.shape[1]); cur = np.zeros(len(c))
        qids = q[q.qid.isin(set(c.qid[mask]))].qid.values
        for _ in range(steps):
            best, bj = -1, None
            for j in range(Z.shape[1]):
                s = cur + Z[:, j]
                v = B.rr_per_query(c.qid.values[mask], s[mask], y[mask].astype(bool), all_qids=qids).mean()
                if v > best:
                    best, bj = v, j
            wts[bj] += 1; cur = cur + Z[:, bj]
        return wts
    s_c17 = np.zeros(len(c))
    for k in range(5):
        wts = greedy(isF & (fold != k)); te = isF & (fold == k)
        s_c17[te] = Z[te] @ wts
    wts = greedy(isF)
    s_c17[~isF] = Z[~isF] @ wts
    print('C17 weights (all F):', dict(zip(ch.keys(), wts.tolist())))
    report('C17_greedy', s_c17)
    # ---------------- wave 2 ranker ideas
    # C21 listwise features: rank and gap-to-best of key raw features inside the isomer list
    key = ['fz', 'fp_ll', 'fr_int', 'ap', 'best_tan', 'el_sum', 'fz_single', 'fz_merged']
    L = []
    for f in key:
        v = c[f].values.astype(np.float64)
        L.append(rank_in_query(c.qid.values, v))
        L.append(v - pd.Series(v).groupby(c.qid.values).transform('max').values)
    XL = np.column_stack([X] + L).astype(np.float32)
    report('C21_listwise', cv_scores(q, c, XL, y))
    # C13 quality weights: log number of query peaks x spectra
    qual = np.log1p(c.q_npeaks.values.astype(np.float64)) * np.log1p(c.n_query.values.astype(np.float64))
    qual = (qual / np.nanmean(qual)).astype(np.float32)
    report('C13_quality', cv_scores(q, c, X, y, weight=qual))
    # C14 drift filter: drop the 10 features whose candidate distribution differs most between F and P (KS)
    from scipy.stats import ks_2samp
    ks = {f: ks_2samp(c.loc[isF, f].values, c.loc[~isF, f].values).statistic for f in feats_nolib}
    drop = sorted(ks, key=ks.get, reverse=True)[:10]
    print('C14 dropped:', [(f, round(ks[f], 3)) for f in drop])
    keep = [f for f in feats_nolib if f not in drop]
    report('C14_driftdrop', cv_scores(q, c, c[keep].values.astype(np.float32), y))
    # C15 / D17 adversarial importance weights at query level (P vs F), weights applied to F training queries
    from sklearn.linear_model import LogisticRegression
    agg = c.groupby('qid')[feats_nolib].mean()
    lab = (qinfo.panel.reindex(agg.index) == 'P').astype(int).values
    mu, sd = agg.mean(), agg.std().replace(0, 1)
    A = ((agg - mu) / sd).fillna(0).values
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(A, lab)
    pq = clf.predict_proba(A)[:, 1]
    wq = pd.Series(np.clip(pq / np.maximum(1 - pq, 1e-3), 0.05, 20.0), index=agg.index)
    wq = wq / wq[lab == 0].mean()
    from sklearn.metrics import roc_auc_score
    print('C15 adversarial AUC (in-sample):', round(roc_auc_score(lab, pq), 3))
    report('C15_advweight', cv_scores(q, c, X, y, weight=wq.reindex(c.qid.values).values.astype(np.float32)))
    # B01 Percolator-style self-training on P: confident P top-1 as pseudo-labels, refit with F labels
    zb_ = B.zscore_within(c.qid.values, base)
    top = pd.Series(base).groupby(c.qid.values).rank(ascending=False, method='first').values == 1
    gap = pd.Series(zb_).groupby(c.qid.values).transform(lambda x: np.sort(x.values)[-1] - (np.sort(x.values)[-2] if len(x) > 1 else 0)).values
    conf_q = (gap >= np.quantile(gap[top & ~isF], 0.5))
    ypl = np.where(isF, y, (top & conf_q).astype(np.int32))
    trm = isF | (~isF & pd.Series(conf_q).groupby(c.qid.values).transform('max').values.astype(bool))
    import lightgbm as lgb
    p_ = dict(B.LGB_PARAMS)
    s_b01 = base.copy()
    preds = []
    for sd_ in (0, 1):
        p_['seed'] = sd_
        ds = lgb.Dataset(X[trm], label=ypl[trm].astype(np.float32), group=B.group_sizes(c.qid.values[trm]))
        preds.append(lgb.train(p_, ds, num_boost_round=400).predict(X[~isF]))
    s_b01[~isF] = np.mean(preds, 0)
    report('B01_selftrain_P', s_b01)
    # C09 duo stage: pairwise model on (top1, top2) of the base, swap when P(second is better) > 0.5
    feats_d = feats_nolib
    r1 = pd.Series(base).groupby(c.qid.values).rank(ascending=False, method='first').values
    i1 = np.flatnonzero(r1 == 1); i2 = np.flatnonzero(r1 == 2)
    q1 = c.qid.values[i1]; q2 = c.qid.values[i2]
    m2 = pd.Series(i2, index=q2)
    common = [qq for qq in q1 if qq in m2.index]
    a = pd.Series(i1, index=q1).reindex(common).values; b = m2.reindex(common).values
    D = (c.loc[b, feats_d].values - c.loc[a, feats_d].values).astype(np.float32)
    lab2 = c.is_truth.values[b].astype(int)
    pan = qinfo.panel.reindex(common).values; fo = qinfo.grp_fold.reindex(common).values
    prob = np.zeros(len(common))
    pb = dict(objective='binary', learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.7,
              verbose=-1, num_threads=6)
    for k in range(5):
        tr = (pan != 'P') & (fo != k); te = (pan != 'P') & (fo == k)
        if tr.sum() and te.sum():
            prob[te] = lgb.train(pb, lgb.Dataset(D[tr], label=lab2[tr]), 200).predict(D[te])
    trF = pan != 'P'
    prob[~trF] = lgb.train(pb, lgb.Dataset(D[trF], label=lab2[trF]), 200).predict(D[~trF])
    s_c09 = base.copy()
    for qq_, aa, bb, pp in zip(common, a, b, prob):
        if pp > 0.5:
            s_c09[bb] = base[aa] + 1e-6
    report('C09_duo', s_c09)
    json.dump({'results': res, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    json.dump(res, open(OUT / 'rankers.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

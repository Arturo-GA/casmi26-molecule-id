"""LOWCONF_JUDGE_20261205: documentation-free judge applied only to low-confidence lists (step 1 of the 5-dic plan).

See PROTOCOL.txt (rule fixed before running). Reuses the sigbench_20261202 bench, caches and signals read-only.
Universe U = top-30 of base A (100 % signal coverage). Bases A, B, C (C = B + library overlay lib_max >= 0.80,
primary). Judge J2 = engine features without the 12 library features + fr_pub + NP RDKit + BUN2 (J0 without BUN2),
LightGBM lambdarank OOF (F by grp_fold, P by all F). Confidence p1 = logistic regression on label-free list features.
Policy G(q, lam): lists below the q-quantile of p1 get their top-25 reordered by z(1/pos) + lam z(J); nested choice on
F, P uses the all-F choice with the 0.16 S1 / 0.84 S2 weighted quantile.
Outputs: results/summary.json, results/deltas.csv, results/diag.csv, $CASMI_RUN_DIR/metrics.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202'
sys.path.insert(0, str(SB))
os.environ.setdefault('V3CODE', str(SB / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import topk_mask, LIB_FEATS  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
SIG = SB / 'data' / 'signals'
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
LAMS = [0.5, 1.0, 2.0, 4.0, np.inf]
W_S1, W_S2 = 0.16, 0.84
OVERLAY = 0.80
K = 25
N_BOOT = 2000
BUN2 = BUNDLES['BUN2']
P1_FEATS = ['m12', 'm15', 'z1', 'lead_lib', 'max_lib', 'overlay_lead', 'lead_fz_z', 'lead_fz_rank', 'lead_ap',
            'lead_best_tan', 'nform5', 'grp25', 'log_ncand']
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def lam_key(lam):
    return 'inf' if np.isinf(lam) else f'{lam:g}'


# ----------------------------------------------------------------------------------------------- data
def load():
    q, c, feats = B.load()
    A = np.load(SB / 'cache' / 'base.npy')
    Bn = np.load(SB / 'cache' / 'base_full_nolib.npy')
    assert len(A) == len(c) == len(Bn)
    U = topk_mask(c, A, 30)
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col not in S.columns]])
    covered = S.index.isin(pd.read_parquet(SIG / 'knn.parquet').index)
    assert covered[U].all(), 'U must be fully covered by the signal tables'
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').set_index('pid').np_rdkit
    cu = c.loc[U].reset_index(drop=True)
    Su = S.loc[U].reset_index(drop=True)
    cu['np_rdkit'] = pm.reindex(cu.pid.values).values
    return q, c, feats, A, Bn, U, cu, Su


def ranks(qid, s):
    return pd.Series(s).groupby(qid).rank(ascending=False, method='first').values


def shuffle_within(qid, M, seed):
    """Permute the rows of M jointly inside each query (rows must be grouped by query)."""
    codes = pd.factorize(qid)[0]
    assert (np.diff(codes) >= 0).all(), 'rows must be grouped by query'
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(codes)), codes))
    assert np.array_equal(codes[order], codes)
    return M[order]


# ----------------------------------------------------------------------------------------------- confidence
def list_feats(cu, qid, order_score, cont_score, top):
    d = pd.DataFrame({'qid': qid, 'o': order_score, 's': cont_score, 'lib': cu.lib_max.fillna(0).values,
                      'fz_z': cu.fz_z.values, 'fz_rank': cu.fz_rank.values, 'ap': cu.ap.values,
                      'best_tan': cu.best_tan.values, 'formula': cu.formula.values, 't': cu.is_truth.values,
                      'pid': cu.pid.values, 'n_cand': cu.n_cand.values})[top]
    d = d.sort_values(['qid', 'o'], ascending=[True, False], kind='mergesort')
    d['pos'] = d.groupby('qid', sort=False).cumcount()
    g = d.groupby('qid', sort=False)
    first = d[d.pos == 0].set_index('qid')
    s2 = d[d.pos == 1].set_index('qid').s.reindex(first.index)
    s5 = d[d.pos == 4].set_index('qid').s.reindex(first.index)
    slast = g.s.last().reindex(first.index)
    mu, sd = g.s.mean().reindex(first.index), g.s.std().reindex(first.index).fillna(0)
    L = pd.DataFrame(index=first.index)
    L['m12'] = (first.s - s2).fillna(0)
    L['m15'] = (first.s - s5.fillna(slast)).fillna(0)
    L['z1'] = ((first.s - mu) / sd.where(sd > 1e-12, 1.0)).fillna(0)
    L['lead_lib'] = first.lib
    L['max_lib'] = g.lib.max().reindex(first.index)
    L['overlay_lead'] = (first.lib >= OVERLAY).astype(float)
    L['lead_fz_z'] = first.fz_z
    L['lead_fz_rank'] = first.fz_rank
    L['lead_ap'] = first.ap
    L['lead_best_tan'] = first.best_tan
    L['nform5'] = d[d.pos < 5].groupby('qid', sort=False).formula.nunique().reindex(first.index)
    lf = first.formula.reindex(d.qid.values).values
    L['grp25'] = pd.Series(d.formula.values == lf).groupby(d.qid.values).sum().reindex(first.index)
    L['log_ncand'] = np.log1p(first.n_cand.astype(float))
    L['target'] = first.t.astype(int)
    L['lead_pid'] = first.pid
    return L


def fit_p1(L, q):
    qi = q.set_index('qid')
    L = L.reindex(q.qid.values)
    X = L[P1_FEATS].astype(float).fillna(0).values
    y = L.target.fillna(0).astype(int).values
    panel = qi.panel.reindex(L.index).values
    fold = qi.grp_fold.reindex(L.index).values
    p = np.zeros(len(L))
    isF = panel != 'P'

    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    for k in range(5):
        tr = isF & (fold == fold) & (fold != k)
        te = isF & (fold == k)
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    p[~isF] = model().fit(X[isF], y[isF]).predict_proba(X[~isF])[:, 1]
    return p


# ----------------------------------------------------------------------------------------------- policy
def wquantile(x, w, qq):
    if qq >= 1.0:
        return np.inf
    o = np.argsort(x, kind='mergesort')
    cw = np.cumsum(w[o])
    cw = cw / cw[-1]
    i = int(np.searchsorted(cw, qq))
    return x[o][min(i, len(x) - 1)]


def gate(p1v, sel, qq, w=None):
    x = p1v[sel]
    ww = np.ones(x.size) if w is None else w[sel]
    tau = wquantile(x, ww, qq)
    return np.ones(x.size, bool) if not np.isfinite(tau) else (x < tau)


def policy(p1v, sel, qq, lam, rrb, rrl, w=None):
    low = gate(p1v, sel, qq, w)
    return np.where(low, rrl[lam][sel], rrb[sel]), low


def select_eval(p1v, rrb, rrl, ctx):
    isF, isP, fold, wP = ctx['isF'], ctx['isP'], ctx['fold'], ctx['wP']
    grid = [(qq, lam) for qq in QS for lam in LAMS]
    rr = rrb.copy()
    chosen = {}
    for k in range(5):
        tr = isF & (fold != k)
        te = isF & (fold == k)
        best = max(grid, key=lambda gq: policy(p1v, tr, gq[0], gq[1], rrb, rrl)[0].mean())
        rr[te] = policy(p1v, te, best[0], best[1], rrb, rrl)[0]
        chosen[k] = (best[0], lam_key(best[1]))
    bestF = max(grid, key=lambda gq: policy(p1v, isF, gq[0], gq[1], rrb, rrl)[0].mean())
    rr[isP], lowP = policy(p1v, isP, bestF[0], bestF[1], rrb, rrl, w=wP)
    return rr, chosen, (bestF[0], lam_key(bestF[1])), float(lowP.mean())


def rr_orders(qid, truth, rank_b, top, J, qall):
    m = top
    qm, tm = qid[m], truth[m]
    inv = 1.0 / rank_b[m]
    zb = B.zscore_within(qm, inv)
    zj = B.zscore_within(qm, J[m])
    rrb = B.rr_per_query(qm, inv, tm, k=K, all_qids=qall).values
    rrl = {}
    for lam in LAMS:
        sc = zj + 1e-6 * zb if np.isinf(lam) else zb + lam * zj
        rrl[lam] = B.rr_per_query(qm, sc, tm, k=K, all_qids=qall).values
    sc_inf = zj + 1e-6 * zb
    jl = pd.DataFrame({'qid': qm, 's': sc_inf, 'r': np.arange(m.sum())}).sort_values(
        ['qid', 's'], ascending=[True, False], kind='mergesort').groupby('qid').head(1)
    j_lead = pd.Series(np.flatnonzero(m)[jl.r.values], index=jl.qid.values).reindex(qall)
    return rrb, rrl, j_lead


# ----------------------------------------------------------------------------------------------- reports
def mix(pairs, rra, rrb_, seed=0):
    a = pd.Series(rra, index=pairs['qall'])
    b = pd.Series(rrb_, index=pairs['qall'])
    s1, s2 = pairs['S1'], pairs['S2']
    d1 = b.reindex(s1).values - a.reindex(s1).values
    d2 = b.reindex(s2).values - a.reindex(s2).values
    dm = W_S1 * d1 + W_S2 * d2
    rng = np.random.default_rng(seed)
    bs = rng.choice(dm, (N_BOOT, len(dm))).mean(1)
    ma = W_S1 * a.reindex(s1).mean() + W_S2 * a.reindex(s2).mean()
    return dict(n=len(dm), mrr_a=float(ma), mrr_b=float(ma + dm.mean()), delta=float(dm.mean()),
                lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                up=int((dm > 1e-9).sum()), down=int((dm < -1e-9).sum()))


def table(q, rra, rrb_, pairs, name):
    d = B.paired_delta(q, pd.Series(rra, index=q.qid.values), pd.Series(rrb_, index=q.qid.values), n_boot=N_BOOT)
    d.insert(0, 'name', name)
    m = mix(pairs, rra, rrb_)
    rows = d.to_dict('records')
    rows.append(dict(name=name, panel='P', scenario='MIX', n=m['n'], mrr_a=m['mrr_a'], mrr_b=m['mrr_b'],
                     delta=m['delta'], lo=m['lo'], hi=m['hi'], rescues=m['up'], losses=m['down']))
    return rows, m


def short(rows):
    dd = {r['panel'] + r['scenario']: r for r in rows}
    return ' | '.join(f"{k} {dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}]"
                      for k in ['PS1', 'PS2', 'PMIX', 'F1S2', 'F2S2', 'F2S1', 'ALL'] if k in dd)


def main():
    q, c, feats, A, Bn, U, cu, Su = load()
    qall = q.qid.values
    qi = q.set_index('qid')
    panel = qi.panel.reindex(qall).values
    scen = qi.scenario.reindex(qall).values
    fold = qi.grp_fold.reindex(qall).values
    isF, isP = panel != 'P', panel == 'P'
    nS1, nS2 = int((isP & (scen == 'S1')).sum()), int((isP & (scen == 'S2')).sum())
    wP = np.where(scen == 'S1', W_S1 / max(nS1, 1), W_S2 / max(nS2, 1))
    ctx = dict(isF=isF, isP=isP, fold=fold, wP=wP)
    Pq = q[q.panel == 'P'][['qid', 'scenario', 'grp']]
    pv = Pq.pivot(index='grp', columns='scenario', values='qid')
    assert pv.shape == (250, 2) and pv.notna().all().all(), pv.shape
    pairs = dict(qall=qall, S1=pv['S1'].values, S2=pv['S2'].values)
    qid, truth = cu.qid.values, cu.is_truth.values
    log(f'U rows {len(cu)} of {len(c)}; queries {len(qall)}; P pairs {len(pv)}')

    # contract: A's top-25 inside U reproduces A's global top-25 reciprocal ranks
    rrA_full = B.rr_per_query(c.qid.values, A, c.is_truth.values, k=K, all_qids=qall).values
    sA, sB = A[U], Bn[U]
    lib = cu.lib_max.fillna(0).values
    sC = sB + np.where(lib >= OVERLAY, 1000.0 + 100.0 * lib, 0.0)
    bases = {'A': (sA, sA), 'B': (sB, sB), 'C': (sC, sB)}
    rk = {b: ranks(qid, s[0]) for b, s in bases.items()}
    top = {b: rk[b] <= K for b in bases}
    rrA_u = B.rr_per_query(qid[top['A']], 1.0 / rk['A'][top['A']], truth[top['A']], k=K, all_qids=qall).values
    ndiff = int((~np.isclose(rrA_full, rrA_u)).sum())
    log(f'contract A-in-U: {ndiff} queries differ (ties in A broken by row order inside U)')
    assert ndiff <= 3, 'contract: A top-25 within U must reproduce global A top-25'

    in_u = pd.Series(truth).groupby(qid).any().reindex(qall).fillna(False).values
    cov = {'truth_in_U': {f'{p}{s}': float(in_u[(panel == p) & (scen == s)].mean())
                          for p, s in sorted(set(zip(panel, scen)))}}

    # judges
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    X0 = np.column_stack([Su['fr_pub'].values, cu.np_rdkit.values])
    X2 = np.column_stack([X0, Su[BUN2].values])
    names0 = ['fr_pub', 'np_rdkit']
    cov['bun2_finite_in_U'] = {col: float(np.isfinite(Su[col].values).mean()) for col in BUN2}
    J = {}
    J['J2'] = B.base_scores(q, cu, feats_nolib, extra=X2, extra_names=names0 + BUN2, seeds=(0, 1))
    log('J2 done')
    J['J0'] = B.base_scores(q, cu, feats_nolib, extra=X0, extra_names=names0, seeds=(0, 1))
    log('J0 done')
    J['J2_s45'] = B.base_scores(q, cu, feats_nolib, extra=X2, extra_names=names0 + BUN2, seeds=(4, 5))
    log('J2 seeds 4,5 done')
    for s in (11, 12):
        Xs = np.column_stack([X0, shuffle_within(qid, Su[BUN2].values, s)])
        J[f'J2shuf_{s}'] = B.base_scores(q, cu, feats_nolib, extra=Xs, extra_names=names0 + BUN2, seeds=(0, 1))
        log(f'J2 shuffled {s} done')
    for s in (21, 22, 23):
        J[f'gauss_{s}'] = np.random.default_rng(s).normal(size=len(cu))

    rows, summary, diag_rows = [], {'coverage': cov, 'bases': {}, 'judges': list(J)}, []
    for b, (so, sc_) in bases.items():
        L = list_feats(cu, qid, so, sc_, top[b])
        p1 = fit_p1(L, q)
        Lr = L.reindex(qall)
        lead_ok = Lr.target.fillna(0).values.astype(bool)
        # p1 quality (descriptive): OOF AUC on F and P-mixture-weighted AUC
        from sklearn.metrics import roc_auc_score
        auc_F = float(roc_auc_score(lead_ok[isF], p1[isF]))
        auc_P = float(roc_auc_score(lead_ok[isP], p1[isP], sample_weight=wP[isP]))
        bsum = {'p1_auc_F': auc_F, 'p1_auc_Pmix': auc_P, 'variants': {}}
        rr_base = None
        for jn, Jv in J.items():
            rrb, rrl, j_lead = rr_orders(qid, truth, rk[b], top[b], Jv, qall)
            if rr_base is None:
                rr_base = rrb
                bsum['base_mrr'] = {f'{p}{s}': float(rrb[(panel == p) & (scen == s)].mean())
                                    for p, s in sorted(set(zip(panel, scen)))}
                bsum['base_mrr']['PMIX'] = float(W_S1 * rrb[isP & (scen == 'S1')].mean()
                                                 + W_S2 * rrb[isP & (scen == 'S2')].mean())
            # contract: an empty gate reproduces the base exactly
            assert np.array_equal(np.where(np.zeros(len(qall), bool), rrl[np.inf], rrb), rrb)
            rr_pol, chosen, bestF, frac = select_eval(p1, rrb, rrl, ctx)
            tr, m = table(q, rrb, rr_pol, pairs, f'{b}:{jn}')
            rows += tr
            bsum['variants'][jn] = dict(chosen_F_folds=chosen, chosen_for_P=bestF, gated_frac_P=frac, mix=m,
                                        PS1=next(r for r in tr if r['panel'] == 'P' and r['scenario'] == 'S1'),
                                        PS2=next(r for r in tr if r['panel'] == 'P' and r['scenario'] == 'S2'),
                                        ALL=next(r for r in tr if r['panel'] == 'ALL'))
            log(f'{b}:{jn:11s} P cfg {bestF} gated {frac:.2f} | ' + short(tr))
            if jn == 'J2':
                # random gate control (p1 replaced by uniform noise), same nested selection
                for s in (31, 32, 33):
                    pr = np.random.default_rng(s).random(len(qall))
                    rr_r, ch_r, bF_r, fr_r = select_eval(pr, rrb, rrl, ctx)
                    trr, mr = table(q, rrb, rr_r, pairs, f'{b}:J2_randgate_{s}')
                    rows += trr
                    bsum['variants'][f'J2_randgate_{s}'] = dict(chosen_for_P=bF_r, gated_frac_P=fr_r, mix=mr)
                    log(f'{b}:J2_randgate_{s} P cfg {bF_r} | ' + short(trr))
                # fixed diagnostic q=0.3, lam=inf
                for setname, sel, w in [('P', isP, wP), ('F', isF, None)]:
                    low = np.zeros(len(qall), bool)
                    low[sel] = gate(p1, sel, 0.3, w)
                    ww = (wP if w is not None else np.ones(len(qall)))
                    base_lead = Lr.lead_pid.values
                    jl_pid = pd.Series(cu.pid.values[j_lead.fillna(0).astype(int).values], index=qall).values
                    for sc_name in (['S1', 'S2'] if setname == 'P' else ['S1', 'S2', 'ALL']):
                        mm = sel & low & ((scen == sc_name) if sc_name != 'ALL' else True)
                        n = int(mm.sum())
                        if n == 0:
                            diag_rows.append(dict(base=b, set=setname, scenario=sc_name, n_low=0))
                            continue
                        dis = mm & (jl_pid != base_lead)
                        diag_rows.append(dict(
                            base=b, set=setname, scenario=sc_name, n_low=n,
                            share_of_set=float(mm.sum() / (sel & ((scen == sc_name) if sc_name != 'ALL' else True)).sum()),
                            ans_in_top25=float((rrb[mm] > 0).mean()), base_top1=float((rrb[mm] == 1).mean()),
                            judge_top1=float((rrl[np.inf][mm] == 1).mean()),
                            mrr_base=float(rrb[mm].mean()), mrr_judge=float(rrl[np.inf][mm].mean()),
                            n_disagree=int(dis.sum()),
                            judge_right_when_disagree=float((rrl[np.inf][dis] == 1).mean()) if dis.any() else np.nan,
                            base_right_when_disagree=float((rrb[dis] == 1).mean()) if dis.any() else np.nan))
                    if setname == 'P':
                        rr_fix = np.where(low, rrl[np.inf], rrb)
                        mfix = mix(pairs, rrb, rr_fix)
                        bsum['fixed_q03_inf_mix'] = mfix
                        log(f'{b}: fixed q=0.3 lam=inf P mix {mfix["delta"]:+.4f} [{mfix["lo"]:+.4f},{mfix["hi"]:+.4f}]')
        summary['bases'][b] = bsum

    # rule (base C, J2)
    vC = summary['bases']['C']['variants']
    rule = {
        'a_PS1_ge_-0.002': vC['J2']['PS1']['delta'] >= -0.002,
        'b_mix_ge_0.010_lo_gt_0': vC['J2']['mix']['delta'] >= 0.010 and vC['J2']['mix']['lo'] > 0,
        'c_gauss_le_0.003': all(vC[f'gauss_{s}']['mix']['delta'] <= 0.003 for s in (21, 22, 23)),
        'd_rep45_gt_0': vC['J2_s45']['mix']['delta'] > 0,
    }
    rule['PASS'] = all(rule.values())
    summary['rule_baseC_J2'] = rule
    summary['seconds'] = time.time() - T0
    pd.DataFrame(rows).to_csv(OUT / 'deltas.csv', index=False)
    pd.DataFrame(diag_rows).to_csv(OUT / 'diag.csv', index=False)
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    json.dump({'rule': rule, 'mixC_J2': vC['J2']['mix'], 'seconds': summary['seconds']},
              open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    log(f'RULE {rule}')


if __name__ == '__main__':
    main()

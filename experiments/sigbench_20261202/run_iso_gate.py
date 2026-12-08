"""Gated isomer layer (sigbench_20261202, 3-dic-2026, Enmienda 11).

run_iso_layer showed that the isomer layer (rerank_multi with an isomer ranker IR) helps class 2 (S2) on the base
without library features but hurts class 1 (S1), because IR does not see library evidence. Gate: apply the layer only
when g = max(lib_max over the base's top 25) < tau (AUC S1 vs S2 = 0.88 on F, 0.87 on P). No retraining: IR scores
come from results/iso_layer/ir_scores.parquet; bases A (cache/base.npy) and B (cache/base_full_nolib.npy).
Grid: lam in {0.5, 1, 2, inf}; tau = quantile p of g over the S1 queries of F, p in {0.05, 0.10, 0.20, 0.30, 0.50},
or no gate. (lam, tau) chosen on F only (in-sample for F) by the test class mix 0.16 x delta(S1) + 0.84 x delta(S2).
P is evaluated once with F's choice: delta P-S1, P-S2 and the per-molecule mix (P-S1 and P-S2 are the same 250
molecules, paired by grp; bootstrap 2000 over molecules).
Rule fixed before running: pass if on base B the P mix has IC95 > 0 and P-S2 IC95 > 0, on base A the P mix does not
fall below -0.002, and the bundle increment (IR2 - IR0, same gate and lam) has a P mix > 0 on both bases.
Outputs: results/iso_layer/gate_grid.csv, gate_choice.csv, gate_rule.json, run metrics.json.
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
from run_iso_layer import positions, rr_from_pos, layer_rr, TOPN  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
W1 = 0.16                      # class-1 share of the hidden test (classes 2+3: 0.84)
LAMS = [0.5, 1.0, 2.0, np.inf]
PS = [0.05, 0.10, 0.20, 0.30, 0.50, None]
KEYS = ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']


def mix_F(q, rr_a, rr_b):
    d = q[['qid', 'panel', 'scenario']].copy()
    d['x'] = rr_b.reindex(d.qid).values - rr_a.reindex(d.qid).values
    f = d[d.panel != 'P']
    return W1 * f[f.scenario == 'S1'].x.mean() + (1 - W1) * f[f.scenario == 'S2'].x.mean()


def mix_P(q, rr_a, rr_b, n_boot=2000, seed=0):
    d = q[q.panel == 'P'][['qid', 'grp', 'scenario']].copy()
    d['x'] = rr_b.reindex(d.qid).values - rr_a.reindex(d.qid).values
    w = d.pivot_table(index='grp', columns='scenario', values='x', aggfunc='mean')
    m = (W1 * w['S1'] + (1 - W1) * w['S2']).values
    rng = np.random.default_rng(seed)
    bs = np.array([m[rng.integers(0, len(m), len(m))].mean() for _ in range(n_boot)])
    return dict(mix=float(m.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                d1=float(w['S1'].mean()), d2=float(w['S2'].mean()), n=int(len(m)))


def main():
    t0 = time.time()
    q, c, feats = B.load()
    qid = c.qid.values
    truth = c.is_truth.values.astype(bool)
    allq = q.qid.values
    irs = pd.read_parquet(OUT / 'ir_scores.parquet')
    m = c[['qid', 'pid']].merge(irs[['qid', 'pid', 'IR0', 'IR2']], on=['qid', 'pid'], how='left')
    assert len(m) == len(c) and (m.qid.values == qid).all()
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    assert np.isfinite(m.IR2.values[grp]).all() and np.isfinite(m.IR0.values[grp]).all()
    ir = {'IR0': m.IR0.values, 'IR2': m.IR2.values}
    qi = q.set_index('qid')
    isF_S1 = (qi.panel != 'P') & (qi.scenario == 'S1')
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'), 'B': np.load(Path(B.CACHE) / 'base_full_nolib.npy')}
    grid, choice, rule = [], [], {}
    for bname, bs in bases.items():
        pos = positions(qid, bs)
        rr0 = rr_from_pos(qid, pos, truth, allq)
        g = pd.Series(np.where(pos <= TOPN, c.lib_max.values.astype(float), np.nan)).groupby(qid).max()
        g = g.reindex(allq)
        taus = {p: (float(np.nanquantile(g[isF_S1.reindex(allq).values].values, p)) if p is not None else np.inf)
                for p in PS}   # nanquantile: 17 queries have no candidate rows (g NaN); first run used quantile -> NaN taus
        lay = {}
        for irn in ['IR0', 'IR2']:
            for lam in LAMS:
                for p, tau in taus.items():
                    on = (g < tau).reindex(qid).values           # gate per row (query-level)
                    x = np.where(on, ir[irn], np.nan)
                    rr = layer_rr(qid, pos, grp, truth, x, lam, allq)
                    lay[(irn, lam, p)] = rr
                    mp = mix_P(q, rr0, rr)
                    grid.append(dict(base=bname, ir=irn, lam=lam, p=p, tau=tau, gated_share_S2=float(
                        (g[(qi.scenario.reindex(allq) == 'S2').values] < tau).mean()), gated_share_S1=float(
                        (g[(qi.scenario.reindex(allq) == 'S1').values] < tau).mean()), mixF=mix_F(q, rr0, rr), **{
                        f'P_{k}': v for k, v in mp.items()}))
        G = pd.DataFrame([r for r in grid if r['base'] == bname])
        for irn in ['IR0', 'IR2']:
            sel = G[G.ir == irn].sort_values('mixF', ascending=False).iloc[0]
            lam, p = sel.lam, (None if pd.isna(sel.p) else sel.p)
            rr = lay[(irn, lam, p)]
            d = B.paired_delta(q, rr0, rr)
            mp = mix_P(q, rr0, rr)
            print(f'[{bname}] {irn} chosen on F: lam {lam} p {p} tau {sel.tau:.4f} mixF {sel.mixF:+.4f} | P mix '
                  f"{mp['mix']:+.4f} [{mp['lo']:+.4f},{mp['hi']:+.4f}] (S1 {mp['d1']:+.4f}, S2 {mp['d2']:+.4f}) | "
                  + fmt(d, KEYS), flush=True)
            choice.append(dict(base=bname, ir=irn, lam=lam, p=p, tau=sel.tau, mixF=sel.mixF,
                               **{f'P_{k}': v for k, v in mp.items()},
                               **{f"{r['panel']}{r['scenario']}_{s}": r[s] for r in d.to_dict('records')
                                  for s in ['delta', 'lo', 'hi']}))
            if irn == 'IR2':
                inc = mix_P(q, lay[('IR0', lam, p)], rr)
                di = B.paired_delta(q, lay[('IR0', lam, p)], rr)
                print(f'[{bname}] BUN increment at IR2 choice: P mix {inc["mix"]:+.4f} [{inc["lo"]:+.4f},{inc["hi"]:+.4f}] | '
                      + fmt(di, KEYS), flush=True)
                psd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
                rule[bname] = dict(lam=lam, p=p, P_mix=mp['mix'], P_mix_lo=mp['lo'], PS2_lo=psd['PS2']['lo'],
                                   inc_P_mix=inc['mix'], inc_P_mix_lo=inc['lo'])
    pd.DataFrame(grid).to_csv(OUT / 'gate_grid.csv', index=False)
    pd.DataFrame(choice).to_csv(OUT / 'gate_choice.csv', index=False)
    passed = (rule['B']['P_mix_lo'] > 0 and rule['B']['PS2_lo'] > 0 and rule['A']['P_mix'] >= -0.002
              and rule['A']['inc_P_mix'] > 0 and rule['B']['inc_P_mix'] > 0)
    res = dict(seconds=time.time() - t0, rule=rule, passed=bool(passed))
    json.dump(res, open(OUT / 'gate_rule.json', 'w'), indent=1, default=float)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    print('RULE', json.dumps(rule, default=float), 'passed', passed, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

"""Isomer layer with the continuous base score (sigbench_20261202, 3-dic-2026, Enmienda 12).

Same as run_iso_gate.py, but the layer fuses z(base score) + lam z(IR) inside the truth-formula group of the top 25
(instead of z(1/(i+1))), so the base's confidence on class 1 can hold the isomer ranker back. lam in
{0.25, 0.5, 1, 2, inf}, with and without the Enmienda 11 gate (same p grid), chosen on F only by the test class mix
0.16 x delta(S1) + 0.84 x delta(S2); P evaluated once. Same rule as Enmienda 11.
Deployment caveat fixed before running: the 0.520 feeds 1/(i+1) to rerank_multi; a pass here would need a comparable
continuous score in the notebook (e.g. Engine 1's) and its own test.
Outputs: results/iso_layer/cont_grid.csv, cont_choice.csv, cont_rule.json, run metrics.json.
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
from run_iso_layer import positions, rr_from_pos, zgroup, TOPN  # noqa: E402
from run_iso_gate import mix_F, mix_P, PS, KEYS  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
LAMS = [0.25, 0.5, 1.0, 2.0, np.inf]


def layer_rr_cont(qid, pos, bscore, grp, truth, ir, lam, all_qids):
    """rerank_multi on the truth-formula group inside the top 25 with z(continuous base score) + lam z(IR)."""
    m = grp & (pos <= TOPN)
    d = pd.DataFrame({'qid': qid[m], 'pos': pos[m], 'b': bscore[m], 'ir': ir[m]})
    zb = zgroup(d.qid.values, d.b.values)
    zi = zgroup(d.qid.values, d.ir.values)          # missing -> z 0
    d['f'] = zb + lam * zi if np.isfinite(lam) else zi + 1e-9 * zb
    d = d.sort_values(['qid', 'f', 'pos'], ascending=[True, False, True], kind='mergesort')
    d['k'] = d.groupby('qid').cumcount().values
    slots = d.sort_values(['qid', 'pos'], kind='mergesort')[['qid', 'pos']].copy()
    slots['k'] = slots.groupby('qid').cumcount().values
    d = d.merge(slots.rename(columns={'pos': 'new_pos'}), on=['qid', 'k'], how='left')
    newpos = pos.copy()
    idx = np.flatnonzero(m)
    key = pd.Series(d.new_pos.values, index=pd.MultiIndex.from_arrays([d.qid.values, d.pos.values]))
    newpos[idx] = key.reindex(pd.MultiIndex.from_arrays([qid[idx], pos[idx]])).values
    return rr_from_pos(qid, newpos, truth, all_qids)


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
    ir = {'IR0': m.IR0.values, 'IR2': m.IR2.values}
    qi = q.set_index('qid')
    isF_S1 = (qi.panel != 'P') & (qi.scenario == 'S1')
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'), 'B': np.load(Path(B.CACHE) / 'base_full_nolib.npy')}
    grid, choice, rule = [], [], {}
    for bname, bs in bases.items():
        pos = positions(qid, bs)
        rr0 = rr_from_pos(qid, pos, truth, allq)
        # sanity: lam 0 with the continuous score keeps the base order (z of the score is monotone in the score)
        chk = layer_rr_cont(qid, pos, bs, grp, truth, np.zeros(len(c)), 0.0, allq)
        assert np.allclose(chk.values, rr0.values), 'lam 0 must reproduce the base order'
        g = pd.Series(np.where(pos <= TOPN, c.lib_max.values.astype(float), np.nan)).groupby(qid).max().reindex(allq)
        taus = {p: (float(np.nanquantile(g[isF_S1.reindex(allq).values].values, p)) if p is not None else np.inf)
                for p in PS}
        lay = {}
        for irn in ['IR0', 'IR2']:
            for lam in LAMS:
                for p, tau in taus.items():
                    on = (g < tau).reindex(qid).values
                    rr = layer_rr_cont(qid, pos, bs, grp, truth, np.where(on, ir[irn], np.nan), lam, allq)
                    lay[(irn, lam, p)] = rr
                    mp = mix_P(q, rr0, rr)
                    grid.append(dict(base=bname, ir=irn, lam=lam, p=p, tau=tau, mixF=mix_F(q, rr0, rr),
                                     **{f'P_{k}': v for k, v in mp.items()}))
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
    pd.DataFrame(grid).to_csv(OUT / 'cont_grid.csv', index=False)
    pd.DataFrame(choice).to_csv(OUT / 'cont_choice.csv', index=False)
    passed = (rule['B']['P_mix_lo'] > 0 and rule['B']['PS2_lo'] > 0 and rule['A']['P_mix'] >= -0.002
              and rule['A']['inc_P_mix'] > 0 and rule['B']['inc_P_mix'] > 0)
    res = dict(seconds=time.time() - t0, rule=rule, passed=bool(passed))
    json.dump(res, open(OUT / 'cont_rule.json', 'w'), indent=1, default=float)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    print('RULE', json.dumps(rule, default=float), 'passed', passed, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

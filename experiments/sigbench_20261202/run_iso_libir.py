"""Library-aware isomer ranker under the leader-protected layer (sigbench_20261202, 3-dic-2026, Enmienda 16).

IR0L = the 80 engine features (library features included) + fr_pub + NP-likeness; IR2L = IR0L + BUN2.
Same leak-free protocol as run_iso_layer.fit_predict (trained on ISO rows of S2, predicted on the truth-formula rows
of every query, F by identity fold, P by all-F), LightGBM seeds (0, 1). Layer of Enmienda 13: the group's lib_max
leader keeps its slot when its margin is >= gap; gap x lam grid chosen on F only by the test class mix
0.16 x delta(S1) + 0.84 x delta(S2); P evaluated once. Bases A (with library features) and B (without).
The library-blind IR2 of Enmienda 9 (same seeds, results/iso_layer/ir_scores.parquet) is put through the same grid as
a reproduction check of Enmienda 13 and as a descriptive comparison.
Rule fixed before running: passes if on base A the P mix has IC95 > 0, on base B the P mix is > 0, and the bundle
increment (IR2L - IR0L at the IR2L choice) has P mix > 0 on both bases.
Outputs: results/iso_layer/libir_scores.parquet, libir_grid.csv, libir_choice.csv, libir_rule.json, run metrics.json.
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
from run_wave1 import iso_mask  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402
from run_bundle_more import fmt  # noqa: E402
from run_iso_layer import fit_predict, positions, rr_from_pos, layer_rr  # noqa: E402
from run_iso_gate import mix_F, mix_P, KEYS  # noqa: E402
from run_iso_protect import protected_leaders, LAMS, GAPS  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
SIG = HERE / 'data' / 'signals'
IRS = ['IR0L', 'IR2L', 'IR2']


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
    qid = c.qid.values
    truth = c.is_truth.values.astype(bool)
    allq = q.qid.values
    mi = iso_mask(q, c)
    tf = c[c.is_truth].groupby('qid').formula.first()
    grp = c.formula.values == tf.reindex(c.qid).values
    print(f'{len(feats)} engine features, BUN2 {cols}', flush=True)
    X0 = np.column_stack([c[feats].values.astype(np.float32), S['fr_pub'].values.astype(np.float32),
                          c.np_likeness.values.astype(np.float32)])
    X2 = np.column_stack([X0, S[cols].values.astype(np.float32)])
    t1 = time.time()
    ir = {'IR0L': fit_predict(q, c, X0, mi, grp | mi), 'IR2L': fit_predict(q, c, X2, mi, grp | mi)}
    print(f'IR0L / IR2L trained ({time.time() - t1:.0f}s)', flush=True)
    pd.DataFrame({'qid': qid, 'pid': c.pid.values, 'IR0L': ir['IR0L'], 'IR2L': ir['IR2L']})[grp].to_parquet(
        OUT / 'libir_scores.parquet', index=False)
    irs = pd.read_parquet(OUT / 'ir_scores.parquet')
    m = c[['qid', 'pid']].merge(irs[['qid', 'pid', 'IR2']], on=['qid', 'pid'], how='left')
    assert len(m) == len(c) and (m.qid.values == qid).all()
    ir['IR2'] = m.IR2.values
    lm = np.nan_to_num(c.lib_max.values.astype(float), nan=0.0)
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'), 'B': np.load(Path(B.CACHE) / 'base_full_nolib.npy')}
    grid, choice, rule = [], [], {}
    for bname, bs in bases.items():
        pos = positions(qid, bs)
        rr0 = rr_from_pos(qid, pos, truth, allq)
        lay = {}
        for gap in GAPS:
            pl = protected_leaders(qid, pos, grp, lm, gap)
            for irn in IRS:
                for lam in LAMS:
                    rr = layer_rr(qid, pos, grp & ~pl, truth, ir[irn], lam, allq)
                    lay[(irn, lam, gap)] = rr
                    mp = mix_P(q, rr0, rr)
                    grid.append(dict(base=bname, ir=irn, lam=lam, gap=gap, mixF=mix_F(q, rr0, rr),
                                     **{f'P_{k}': v for k, v in mp.items()}))
        G = pd.DataFrame([r for r in grid if r['base'] == bname])
        sel_of = {}
        for irn in IRS:
            sel = G[G.ir == irn].sort_values('mixF', ascending=False).iloc[0]
            lam, gap = sel.lam, (None if pd.isna(sel.gap) else sel.gap)
            sel_of[irn] = (lam, gap)
            rr = lay[(irn, lam, gap)]
            d = B.paired_delta(q, rr0, rr)
            mp = mix_P(q, rr0, rr)
            print(f'[{bname}] {irn} chosen on F: lam {lam} gap {gap} mixF {sel.mixF:+.4f} | P mix '
                  f"{mp['mix']:+.4f} [{mp['lo']:+.4f},{mp['hi']:+.4f}] (S1 {mp['d1']:+.4f}, S2 {mp['d2']:+.4f}) | "
                  + fmt(d, KEYS), flush=True)
            choice.append(dict(base=bname, ir=irn, lam=lam, gap=gap, mixF=sel.mixF,
                               **{f'P_{k}': v for k, v in mp.items()},
                               **{f"{r['panel']}{r['scenario']}_{s}": r[s] for r in d.to_dict('records')
                                  for s in ['delta', 'lo', 'hi']}))
            if irn == 'IR2L':
                inc = mix_P(q, lay[('IR0L', lam, gap)], rr)
                di = B.paired_delta(q, lay[('IR0L', lam, gap)], rr)
                print(f'[{bname}] BUN increment at IR2L choice: P mix {inc["mix"]:+.4f} [{inc["lo"]:+.4f},'
                      f'{inc["hi"]:+.4f}] | ' + fmt(di, KEYS), flush=True)
                rule[bname] = dict(lam=lam, gap=gap, P_mix=mp['mix'], P_mix_lo=mp['lo'], P_mix_hi=mp['hi'],
                                   inc_P_mix=inc['mix'], inc_P_mix_lo=inc['lo'])
        # descriptive: library-aware vs library-blind isomer ranker, each at its own F choice
        a, b = lay[('IR2',) + sel_of['IR2']], lay[('IR2L',) + sel_of['IR2L']]
        lib = mix_P(q, a, b)
        print(f'[{bname}] IR2L choice vs IR2 choice (descriptive): P mix {lib["mix"]:+.4f} [{lib["lo"]:+.4f},'
              f'{lib["hi"]:+.4f}] | ' + fmt(B.paired_delta(q, a, b), KEYS), flush=True)
        rule[bname]['vs_IR2_P_mix'] = lib['mix']
        rule[bname]['vs_IR2_P_mix_lo'] = lib['lo']
    pd.DataFrame(grid).to_csv(OUT / 'libir_grid.csv', index=False)
    pd.DataFrame(choice).to_csv(OUT / 'libir_choice.csv', index=False)
    passed = (rule['A']['P_mix_lo'] > 0 and rule['B']['P_mix'] > 0
              and rule['A']['inc_P_mix'] > 0 and rule['B']['inc_P_mix'] > 0)
    res = dict(seconds=time.time() - t0, rule=rule, passed=bool(passed))
    json.dump(res, open(OUT / 'libir_rule.json', 'w'), indent=1, default=float)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    print('RULE', json.dumps(rule, default=float), 'passed', passed, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

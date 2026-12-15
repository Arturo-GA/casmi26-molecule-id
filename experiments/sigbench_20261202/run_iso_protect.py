"""Isomer layer that does not move the group's library leader (sigbench_20261202, 3-dic-2026, Enmienda 13).

Layer of Enmienda 9 (z(1/pos) + lam z(IR) inside the truth-formula group of the top 25), except that the group's
lib_max leader keeps its current slot when its lib_max exceeds the second best by >= gap (and is > 0); the other
members are re-sorted in the remaining slots. Grid: gap in {0.05, 0.1, 0.2, 0.3} or no protection, lam in
{0.5, 1, 2, inf}; chosen on F only by the test class mix 0.16 x delta(S1) + 0.84 x delta(S2); P evaluated once.
Same rule as Enmienda 11. Declared limitation: the gap distributions on P were looked at before this amendment.
Outputs: results/iso_layer/protect_grid.csv, protect_choice.csv, protect_rule.json, run metrics.json.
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
from run_iso_gate import mix_F, mix_P, KEYS  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
LAMS = [0.5, 1.0, 2.0, np.inf]
GAPS = [0.05, 0.1, 0.2, 0.3, None]


def protected_leaders(qid, pos, grp, lm, gap):
    """Boolean mask of rows that are the group's lib_max leader with a margin >= gap over the second best."""
    out = np.zeros(len(qid), bool)
    if gap is None:
        return out
    m = grp & (pos <= TOPN)
    d = pd.DataFrame({'i': np.flatnonzero(m), 'qid': qid[m], 'pos': pos[m], 'lm': lm[m]})
    d = d.sort_values(['qid', 'lm', 'pos'], ascending=[True, False, True], kind='mergesort')
    d['k'] = d.groupby('qid').cumcount().values
    first = d[d.k == 0].set_index('qid')
    second = d[d.k == 1].set_index('qid').lm
    first = first.join(second.rename('lm2'), how='inner')          # groups with >= 2 members
    prot = first[(first.lm > 0) & (first.lm - first.lm2 >= gap)]
    out[prot.i.values] = True
    return out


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
    lm = np.nan_to_num(c.lib_max.values.astype(float), nan=0.0)
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'), 'B': np.load(Path(B.CACHE) / 'base_full_nolib.npy')}
    grid, choice, rule = [], [], {}
    qi = q.set_index('qid')
    for bname, bs in bases.items():
        pos = positions(qid, bs)
        rr0 = rr_from_pos(qid, pos, truth, allq)
        lay = {}
        for gap in GAPS:
            pl = protected_leaders(qid, pos, grp, lm, gap)
            sh = pd.Series(pl).groupby(qid).any().reindex(allq).fillna(False)
            share = {s: float(sh[(qi.scenario.reindex(allq) == s).values].mean()) for s in ['S1', 'S2']}
            tprot = float((pl & truth).sum() / max(pl.sum(), 1))
            for irn in ['IR0', 'IR2']:
                for lam in LAMS:
                    rr = layer_rr(qid, pos, grp & ~pl, truth, ir[irn], lam, allq)
                    lay[(irn, lam, gap)] = rr
                    mp = mix_P(q, rr0, rr)
                    grid.append(dict(base=bname, ir=irn, lam=lam, gap=gap, prot_share_S1=share['S1'],
                                     prot_share_S2=share['S2'], prot_is_truth=tprot, mixF=mix_F(q, rr0, rr),
                                     **{f'P_{k}': v for k, v in mp.items()}))
        G = pd.DataFrame([r for r in grid if r['base'] == bname])
        for irn in ['IR0', 'IR2']:
            sel = G[G.ir == irn].sort_values('mixF', ascending=False).iloc[0]
            lam, gap = sel.lam, (None if pd.isna(sel.gap) else sel.gap)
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
            if irn == 'IR2':
                inc = mix_P(q, lay[('IR0', lam, gap)], rr)
                di = B.paired_delta(q, lay[('IR0', lam, gap)], rr)
                print(f'[{bname}] BUN increment at IR2 choice: P mix {inc["mix"]:+.4f} [{inc["lo"]:+.4f},{inc["hi"]:+.4f}] | '
                      + fmt(di, KEYS), flush=True)
                psd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
                rule[bname] = dict(lam=lam, gap=gap, P_mix=mp['mix'], P_mix_lo=mp['lo'], PS2_lo=psd['PS2']['lo'],
                                   inc_P_mix=inc['mix'], inc_P_mix_lo=inc['lo'])
    pd.DataFrame(grid).to_csv(OUT / 'protect_grid.csv', index=False)
    pd.DataFrame(choice).to_csv(OUT / 'protect_choice.csv', index=False)
    passed = (rule['B']['P_mix_lo'] > 0 and rule['B']['PS2_lo'] > 0 and rule['A']['P_mix'] >= -0.002
              and rule['A']['inc_P_mix'] > 0 and rule['B']['inc_P_mix'] > 0)
    res = dict(seconds=time.time() - t0, rule=rule, passed=bool(passed))
    json.dump(res, open(OUT / 'protect_rule.json', 'w'), indent=1, default=float)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    print('RULE', json.dumps(rule, default=float), 'passed', passed, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

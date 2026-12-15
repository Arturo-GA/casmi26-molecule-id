"""Seed replication of the deployment choice of Enmienda 17 (sigbench_20261202, 3-dic-2026).

IR0L / IR2L (run_iso_libir.py features) retrained with LightGBM seed pairs (4,5) and (6,7), same leak-free protocol.
The fixed configuration chosen by maximin on F with seeds (0,1) (IR2L, lam 2, gap 0.05; leader protection of
Enmienda 13) is evaluated without re-choosing on bases A and B.
Rule fixed before running: holds if for both pairs the P mix is >= -0.002 on A and has IC95 > 0 on B.
Outputs: results/iso_layer/libir_seeds.csv, libir_scores_s45.parquet, libir_scores_s67.parquet, run metrics.json.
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
from run_iso_protect import protected_leaders  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'iso_layer'
SIG = HERE / 'data' / 'signals'
LAM, GAP = 2.0, 0.05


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
    X0 = np.column_stack([c[feats].values.astype(np.float32), S['fr_pub'].values.astype(np.float32),
                          c.np_likeness.values.astype(np.float32)])
    X2 = np.column_stack([X0, S[cols].values.astype(np.float32)])
    lm = np.nan_to_num(c.lib_max.values.astype(float), nan=0.0)
    bases = {'A': np.load(Path(B.CACHE) / 'base.npy'), 'B': np.load(Path(B.CACHE) / 'base_full_nolib.npy')}
    rows, rule = [], {}
    for seeds in [(4, 5), (6, 7)]:
        tag = f's{seeds[0]}{seeds[1]}'
        t1 = time.time()
        ir = {'IR0L': fit_predict(q, c, X0, mi, grp | mi, seeds=seeds),
              'IR2L': fit_predict(q, c, X2, mi, grp | mi, seeds=seeds)}
        pd.DataFrame({'qid': qid, 'pid': c.pid.values, 'IR0L': ir['IR0L'], 'IR2L': ir['IR2L']})[grp].to_parquet(
            OUT / f'libir_scores_{tag}.parquet', index=False)
        print(f'[{tag}] IR0L / IR2L retrained ({time.time() - t1:.0f}s)', flush=True)
        for bname, bs in bases.items():
            pos = positions(qid, bs)
            rr0 = rr_from_pos(qid, pos, truth, allq)
            pl = protected_leaders(qid, pos, grp, lm, GAP)
            rr = layer_rr(qid, pos, grp & ~pl, truth, ir['IR2L'], LAM, allq)
            rr_0l = layer_rr(qid, pos, grp & ~pl, truth, ir['IR0L'], LAM, allq)
            mp = mix_P(q, rr0, rr)
            inc = mix_P(q, rr_0l, rr)
            d = B.paired_delta(q, rr0, rr)
            print(f'[{tag} {bname}] IR2L lam {LAM} gap {GAP}: mixF {mix_F(q, rr0, rr):+.4f} | P mix {mp["mix"]:+.4f} '
                  f'[{mp["lo"]:+.4f},{mp["hi"]:+.4f}] (S1 {mp["d1"]:+.4f}, S2 {mp["d2"]:+.4f}) | BUN inc P mix '
                  f'{inc["mix"]:+.4f} [{inc["lo"]:+.4f},{inc["hi"]:+.4f}] | ' + fmt(d, KEYS), flush=True)
            rows.append(dict(seeds=tag, base=bname, lam=LAM, gap=GAP, mixF=mix_F(q, rr0, rr),
                             **{f'P_{k}': v for k, v in mp.items()}, **{f'inc_{k}': v for k, v in inc.items()},
                             **{f"{r['panel']}{r['scenario']}_{s}": r[s] for r in d.to_dict('records')
                                for s in ['delta', 'lo', 'hi']}))
            rule[f'{tag}_{bname}'] = dict(P_mix=mp['mix'], P_mix_lo=mp['lo'])
    pd.DataFrame(rows).to_csv(OUT / 'libir_seeds.csv', index=False)
    holds = (all(rule[f'{t}_A']['P_mix'] >= -0.002 for t in ['s45', 's67'])
             and all(rule[f'{t}_B']['P_mix_lo'] > 0 for t in ['s45', 's67']))
    res = dict(seconds=time.time() - t0, rule=rule, holds=bool(holds))
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)
    print('RULE', json.dumps(rule, default=float), 'holds', holds, flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

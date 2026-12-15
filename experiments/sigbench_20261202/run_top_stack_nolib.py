"""Variant without the 12 library features (Enmienda 8b). Deployable form inside Engine 1 (sigbench_20261202, 3-dic-2026, Enmienda 8).

The 0.520's Engine 1 is the casmi engine (FPNet + LightGBM rankers). A deployable insertion point is a re-ranker of
Engine 1's top-30 that sees the 80 engine features, Engine 1's own score (stacked: z, gap to top, 1/rank) and the
bundle. Bench analogue: TOP view (top-30 of the full base), model trained on those rows (OOF: F by identity fold,
P by all F), compared with the full base order itself (the order Engine 1 would output).
  stack       80 features + full-base score terms
  stack+BUN2  + BUN2;   stack+BUN4  + BUN4 (deployable minimum)
Deployment rule fixed before running: stack+BUN4 must not lose P-S1 or P-S2 against the full base (delta >= -0.002)
and must improve ALL with IC95 > 0.
Outputs: results/bundle/top_stack.csv, run metrics.json.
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
from run_wave1 import topk_mask, LIB_FEATS  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'bundle'
SIG = HERE / 'data' / 'signals'


def main():
    t0 = time.time()
    q, c, feats = B.load()
    need = sorted(set(BUNDLES['BUN2']) | set(BUNDLES['BUN4']))
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col in need and col not in S]])
    base_full = np.load(Path(B.CACHE) / 'base.npy')
    mt = topk_mask(c, base_full, 30)
    c_top = c.loc[mt].reset_index(drop=True)
    S_top = S.loc[c.index[mt]].reset_index(drop=True)
    qt = c_top.qid.values
    bt = base_full[mt]
    sb = pd.Series(bt)
    r = sb.groupby(qt).rank(ascending=False, method='first').values
    stack = np.column_stack([B.zscore_within(qt, bt), bt - sb.groupby(qt).transform('max').values, 1.0 / r])
    snames = ['e1_z', 'e1_gap', 'e1_inv_rank']
    keys = ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']
    rr_full = B.rr_per_query(qt, bt, c_top.is_truth.values, all_qids=q.qid.values)
    rows, rrs = [], {}
    for name, cols in [('stack', []), ('stack+BUN2', BUNDLES['BUN2']), ('stack+BUN4', BUNDLES['BUN4'])]:
        t1 = time.time()
        X = np.column_stack([stack] + ([S_top[cols].values] if cols else []))
        b2 = B.base_scores(q, c_top, [f for f in feats if f not in LIB_FEATS], extra=X, extra_names=snames + cols)
        rrs[name] = B.rr_per_query(qt, b2, c_top.is_truth.values, all_qids=q.qid.values)
        d = B.paired_delta(q, rr_full, rrs[name])
        print(f'[TOPSTACK-nolib] {name} vs full base ({time.time() - t1:.0f}s) ' + fmt(d, keys), flush=True)
        for rec in d.to_dict('records'):
            rows.append(dict(name=f'{name}_vs_full', **rec))
    for name in ['stack+BUN2', 'stack+BUN4']:
        d = B.paired_delta(q, rrs['stack'], rrs[name])
        print(f'[TOPSTACK-nolib] {name} vs stack ' + fmt(d, keys), flush=True)
        for rec in d.to_dict('records'):
            rows.append(dict(name=f'{name}_vs_stack', **rec))
    pd.DataFrame(rows).to_csv(OUT / "top_stack_nolib.csv", index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

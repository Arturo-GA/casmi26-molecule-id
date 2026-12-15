"""Stage-2 reranker test (sigbench_20261202, 3-dic-2026, Enmienda 6): a deployable form of the bundle gain.

The 0.520 keeps its ranker inside compressed upstream cells, so adding base features there is invasive. Deployable
alternative: a second LightGBM lambdarank model on top of the final list, whose inputs are the list position and
the bundle features. Same OOF protocol as the base (F by identity fold, P by the model of all F).
Views:
  ISO+r   same-formula isomers (class-2 simulation, truth in the list), input order = ISO+r base
  TOP     top-30 of the full inflated base (library features; S1 = class-1 simulation, S2 = class 2)
Feature sets (fixed before running):
  rank     1/r, log r, n (list size) + bundle features + their within-query rank
  score    rank set + z(base score) and base-score gap to the top
Bundles: BUN2 (bench K01) and BUN4 (deployable: bt_llr, bt_nb, fr_llr, kx_xiso).
Outputs: results/stage2/stage2.csv, run metrics.json.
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
from run_wave1 import iso_mask, topk_mask  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'stage2'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'


def fmt(d, keys):
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    return ' | '.join(f"{k} {dd[k]['mrr_a']:.4f}->{dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},"
                      f"{dd[k]['hi']:+.4f}] {dd[k]['rescues']}/{dd[k]['losses']})" for k in keys if k in dd)


def stage2_X(qid, base, S, cols, with_score):
    s = pd.Series(base)
    r = s.groupby(qid).rank(ascending=False, method='first').values
    n = s.groupby(qid).transform('size').values
    X = [1.0 / r, np.log(r), np.log(n)]
    names = ['inv_rank', 'log_rank', 'log_n']
    for col in cols:
        v = S[col].values.astype(np.float64)
        X.append(v); names.append(col)
        X.append(pd.Series(v).groupby(qid).rank(ascending=False, method='average').values / n)
        names.append(col + '_qrank')
    if with_score:
        X.append(B.zscore_within(qid, base)); names.append('base_z')
        X.append(base - s.groupby(qid).transform('max').values); names.append('base_gap')
    return np.column_stack(X), names


def run_view(view, q_v, c_v, base, S, rows, keys):
    qid = c_v.qid.values
    rr0 = B.rr_per_query(qid, base, c_v.is_truth.values, all_qids=q_v.qid.values)
    for bname in ['BUN2', 'BUN4']:
        for fs in ['rank', 'score']:
            t1 = time.time()
            X, names = stage2_X(qid, base, S, BUNDLES[bname], fs == 'score')
            cc = c_v[['qid', 'is_truth']].copy()
            b2 = B.base_scores(q_v, cc, [], extra=X, extra_names=names)
            rr = B.rr_per_query(qid, b2, c_v.is_truth.values, all_qids=q_v.qid.values)
            d = B.paired_delta(q_v, rr0, rr)
            print(f'[{view}] stage2 {bname}:{fs} ({time.time() - t1:.0f}s) ' + fmt(d, keys), flush=True)
            for r in d.to_dict('records'):
                rows.append(dict(view=view, name=f'{bname}:{fs}', **r))
        # control: the same stage-2 model without bundle features (position only, plus score for 'score')
    for fs in ['rank', 'score']:
        X, names = stage2_X(qid, base, S, [], fs == 'score')
        cc = c_v[['qid', 'is_truth']].copy()
        b2 = B.base_scores(q_v, cc, [], extra=X, extra_names=names)
        rr = B.rr_per_query(qid, b2, c_v.is_truth.values, all_qids=q_v.qid.values)
        d = B.paired_delta(q_v, rr0, rr)
        print(f'[{view}] stage2 position-only:{fs} ' + fmt(d, keys), flush=True)
        for r in d.to_dict('records'):
            rows.append(dict(view=view, name=f'none:{fs}', **r))


def main():
    t0 = time.time()
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    sig_cols = sorted(set(sum(BUNDLES.values(), [])))
    S_all = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx', 's2v', 'fp', 'w2']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        keep = [col for col in x.columns if col in sig_cols and col not in S_all]
        S_all = S_all.join(x[keep])
    rows = []
    # ISO+r
    c_iso = c.loc[mi].reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    S_iso = S_all.loc[c.index[mi]].reset_index(drop=True)
    base_isor = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    run_view('ISO+r', q_iso, c_iso, base_isor, S_iso, rows, ['PS2', 'F1S2', 'F2S2', 'ALL'])
    # TOP
    base_full = np.load(Path(B.CACHE) / 'base.npy')
    mt = topk_mask(c, base_full, 30)
    c_top = c.loc[mt].reset_index(drop=True)
    S_top = S_all.loc[c.index[mt]].reset_index(drop=True)
    run_view('TOP', q, c_top, base_full[mt], S_top, rows, ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL'])
    pd.DataFrame(rows).to_csv(OUT / 'stage2.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

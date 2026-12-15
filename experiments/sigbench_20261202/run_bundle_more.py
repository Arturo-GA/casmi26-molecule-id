"""Bundle confirmation (sigbench_20261202, 3-dic-2026, Enmienda 7).

1) Effect size with more training seeds: ISO+r base and ISO+r + BUN2 retrained with seed pairs (4,5) and (6,7);
   each pair is compared with the cached ISO+r base and with the ISO+r retrained on the same seeds (paired by seed).
2) TOP view feature-add: a base trained only on the TOP rows (top-30 of the full inflated base) with all 80 base
   features (library features included) versus the same plus BUN2 / BUN4. Shows whether the bundle still adds when
   the base is stronger and what happens in the class-1 simulation (S1).
Outputs: results/bundle/bundle_more.csv, run metrics.json.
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
from run_wave1 import iso_mask, topk_mask, LIB_FEATS  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'bundle'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'


def fmt(d, keys):
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    return ' | '.join(f"{k} {dd[k]['mrr_a']:.4f}->{dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},"
                      f"{dd[k]['hi']:+.4f}] {dd[k]['rescues']}/{dd[k]['losses']})" for k in keys if k in dd)


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    need = sorted(set(BUNDLES['BUN2']) | set(BUNDLES['BUN4']) | {'fr_pub'})
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col in need and col not in S]])
    rows = []
    # ---- 1) more seeds on ISO+r
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].reset_index(drop=True)
    S_iso = S.loc[c.index[mi]].reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    qid = c_iso.qid.values
    keys = ['PS2', 'F1S2', 'F2S2', 'ALL']
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([S_iso['fr_pub'].values, c_iso.np_likeness.values])
    names0 = ['fr_pub', 'np_likeness']
    cols = BUNDLES['BUN2']
    base0 = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    rr0 = B.rr_per_query(qid, base0, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    for seeds in [(4, 5), (6, 7)]:
        t1 = time.time()
        bn = B.base_scores(q_iso, c_iso, feats_nolib, seeds=seeds, extra=extra0, extra_names=names0)
        bb = B.base_scores(q_iso, c_iso, feats_nolib, seeds=seeds, extra=np.column_stack([extra0, S_iso[cols].values]),
                           extra_names=names0 + cols)
        rrn = B.rr_per_query(qid, bn, c_iso.is_truth.values, all_qids=q_iso.qid.values)
        rrb = B.rr_per_query(qid, bb, c_iso.is_truth.values, all_qids=q_iso.qid.values)
        for lab, a, b in [(f'isor_s{seeds[0]}{seeds[1]}_vs_cached', rr0, rrn),
                          (f'bun2_s{seeds[0]}{seeds[1]}_vs_cached', rr0, rrb),
                          (f'bun2_vs_isor_same_seeds_s{seeds[0]}{seeds[1]}', rrn, rrb)]:
            d = B.paired_delta(q_iso, a, b)
            print(f'[SEEDS] {lab} ({time.time() - t1:.0f}s) ' + fmt(d, keys), flush=True)
            for r in d.to_dict('records'):
                rows.append(dict(view='ISO+r', name=lab, **r))
    # ---- 2) TOP view feature-add (all 80 features incl. library ones)
    base_full = np.load(Path(B.CACHE) / 'base.npy')
    mt = topk_mask(c, base_full, 30)
    c_top = c.loc[mt].reset_index(drop=True)
    S_top = S.loc[c.index[mt]].reset_index(drop=True)
    qt = c_top.qid.values
    keys_t = ['PS2', 'PS1', 'F1S2', 'F2S2', 'F2S1', 'ALL']
    t1 = time.time()
    b_ref = B.base_scores(q, c_top, list(feats), tag='base_top30_ref')   # new cache name: never reuse base.npy
    rr_full = B.rr_per_query(qt, base_full[mt], c_top.is_truth.values, all_qids=q.qid.values)
    rr_ref = B.rr_per_query(qt, b_ref, c_top.is_truth.values, all_qids=q.qid.values)
    d = B.paired_delta(q, rr_full, rr_ref)
    print(f'[TOP] retrained-on-top30 vs full base ({time.time() - t1:.0f}s) ' + fmt(d, keys_t), flush=True)
    for r in d.to_dict('records'):
        rows.append(dict(view='TOP', name='ref_retrained_vs_full', **r))
    for bname in ['BUN2', 'BUN4']:
        t1 = time.time()
        bc = BUNDLES[bname]
        b2 = B.base_scores(q, c_top, list(feats), extra=S_top[bc].values, extra_names=bc)
        rr2 = B.rr_per_query(qt, b2, c_top.is_truth.values, all_qids=q.qid.values)
        d = B.paired_delta(q, rr_ref, rr2)
        print(f'[TOP] +{bname} vs retrained ref ({time.time() - t1:.0f}s) ' + fmt(d, keys_t), flush=True)
        for r in d.to_dict('records'):
            rows.append(dict(view='TOP', name=f'{bname}_vs_ref', **r))
    pd.DataFrame(rows).to_csv(OUT / 'bundle_more.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

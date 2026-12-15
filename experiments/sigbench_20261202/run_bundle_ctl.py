"""Controls for the bundle test (sigbench_20261202, 3-dic-2026, Enmienda 5).

Retraining the LightGBM base changes OOF scores even when the new features carry no information; the paired
bootstrap only covers query sampling. Null distribution of the feature-add delta against ISO+r:
  perm<k>   BUN2 features permuted within each query (seed k = 0, 1, 2): same per-query value distribution, link
            to the candidate broken
  noise     8 Gaussian noise columns
  seed23    ISO+r itself retrained with LightGBM seeds (2, 3) instead of (0, 1)
  bun2s23   BUN2 retrained with seeds (2, 3): is the BUN2 gain stable across training seeds?
Outputs: results/bundle/bundle_ctl.csv, run metrics.json.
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
from run_wave1 import iso_mask, LIB_FEATS  # noqa: E402
from run_bundle import BUNDLES, fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'bundle'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    mi = iso_mask(q, c)
    idx = c.index[mi]
    S = pd.DataFrame(index=idx)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col not in S.columns]].reindex(idx))
    c_iso = c.loc[mi].reset_index(drop=True)
    S = S.reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    qid = c_iso.qid.values
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([S['fr_pub'].values, c_iso.np_likeness.values])
    names0 = ['fr_pub', 'np_likeness']
    base0 = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    rr0 = B.rr_per_query(qid, base0, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    cols = BUNDLES['BUN2']
    X2 = S[cols].values.astype(np.float64)
    order = np.argsort(qid, kind='mergesort')
    starts = np.r_[0, np.flatnonzero(np.diff(qid[order])) + 1, len(qid)]
    rows = []

    def run(label, extra, names, seeds=(0, 1)):
        t1 = time.time()
        b = B.base_scores(q_iso, c_iso, feats_nolib, seeds=seeds, extra=extra, extra_names=names)
        rr = B.rr_per_query(qid, b, c_iso.is_truth.values, all_qids=q_iso.qid.values)
        d = B.paired_delta(q_iso, rr0, rr)
        print(f'[CTL {label}] ({time.time() - t1:.0f}s) ' + fmt(d), flush=True)
        for r in d.to_dict('records'):
            rows.append(dict(name=label, **r))

    for k in range(3):
        rng = np.random.default_rng(k)
        Xp = X2.copy()
        for a, b in zip(starts[:-1], starts[1:]):
            ix = order[a:b]
            Xp[ix] = X2[ix[rng.permutation(len(ix))]]
        run(f'perm{k}', np.column_stack([extra0, Xp]), names0 + cols)
    rng = np.random.default_rng(7)
    run('noise', np.column_stack([extra0, rng.standard_normal((len(c_iso), 8))]), names0 + [f'n{i}' for i in range(8)])
    run('seed23', extra0, names0, seeds=(2, 3))
    run('bun2s23', np.column_stack([extra0, X2]), names0 + cols, seeds=(2, 3))
    pd.DataFrame(rows).to_csv(OUT / 'bundle_ctl.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

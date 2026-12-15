"""Stacking test (sigbench_20261202, 3-dic-2026): do other signals add on top of ISO+r + K01?

New base: the ISO+r LightGBM base with K01 as extra feature(s) (same OOF protocol), cached as
cache/base_isor_<tag>.npy. Then every signal in --param sigs is evaluated on top of it with the bench criterion
(z-blend, lam nested on F, P with the lam of all F), and also on top of the plain ISO+r base for comparison.
  --param k01=kn_w4          feature(s) of family knn / knnx added to the base (comma list)
  --param sigs=k2_score,...  signals from data/signals/*.parquet
Outputs: results/stack/<tag>.csv, run metrics.json.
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

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'stack'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'
K01 = [x for x in str(PARAMS.get('k01', 'kn_w4')).split(',') if x]
SIGS = [x for x in str(PARAMS.get('sigs', 'k2_score,k2_xiso,k2_cons,bt_llr,bt_nb,fr_llr')).split(',') if x]
TAG = str(PARAMS.get('tag', 'k01'))


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    mi = iso_mask(q, c)
    idx = c.index[mi]
    S = pd.DataFrame(index=idx)
    for f in ['frag', 'bt', 'knn', 'knnx', 'k02', 'btml', 'bth2']:
        p = SIG / f'{f}.parquet'
        if p.exists():
            x = pd.read_parquet(p)
            S = S.join(x[[col for col in x.columns if col not in S.columns]].reindex(idx))
    c_iso = c.loc[mi].reset_index(drop=True)
    S = S.reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([S['fr_pub'].values, c_iso.np_likeness.values])
    base0 = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    path = Path(B.CACHE) / f'base_isor_{TAG}.npy'
    if path.exists():
        baseK = np.load(path)
    else:
        baseK = B.base_scores(q_iso, c_iso, feats_nolib, extra=np.column_stack([extra0, S[K01].values]),
                              extra_names=['fr_pub', 'np_likeness'] + K01)
        np.save(path, baseK)
    rr0 = B.rr_per_query(c_iso.qid.values, base0, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    rrK = B.rr_per_query(c_iso.qid.values, baseK, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    d = B.paired_delta(q_iso, rr0, rrK)
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    print(f'[base ISO+r + {"+".join(K01)}] vs ISO+r: ' + ' | '.join(
        f"{k} {dd[k]['mrr_a']:.4f}->{dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] "
        f"{dd[k]['rescues']}/{dd[k]['losses']})" for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd), flush=True)
    rows = [dict(base='ISO+r', test='base_with_' + '+'.join(K01), **r) for r in d.to_dict('records')]
    for name in SIGS:
        if name not in S:
            print('missing', name); continue
        s = S[name].values.astype(np.float64)
        for bname, b in [('ISO+r', base0), ('ISO+r+K01', baseK)]:
            res = B.evaluate(f'stack_{TAG}_{bname}_{name}', q_iso, c_iso, b, s, out_dir=str(OUT))
            print(f'[{bname}] {B.short(res)}', flush=True)
            for r in res['blend_delta']:
                rows.append(dict(base=bname, test=name, lam_F=res['lam_F'], **r))
    pd.DataFrame(rows).to_csv(OUT / f'{TAG}.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

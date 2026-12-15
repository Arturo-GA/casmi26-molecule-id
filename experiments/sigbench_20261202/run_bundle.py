"""Bundle test (sigbench_20261202, 3-dic-2026, Enmienda 4): do the partial signals add up?

Every signal so far gave at most a partial pass (mostly F2, about +0.005 ALL). This test adds bundles of them as
extra LightGBM features of the ISO+r base (same OOF protocol: F by identity fold, P scored by the model of all F)
and also as one z-blend signal (mean of the within-query z of the bundle, lambda nested on F), against ISO+r.
Bundles fixed before running:
  BUN1 spectral likelihoods   bt_llr, bt_nb, btml_nb, fr_llr, fr_prec1
  BUN2 BUN1 + K01             + kn_w4, kn_max, kx_xiso
  BUN3 BUN2 + other partials  + s2v_tan, fp_hubz, fp_learn, w2_ana_tan
  BUN4 deployable minimum     bt_llr, bt_nb, fr_llr, kx_xiso
'Strong' (fixed before running): protocol criterion AND ALL >= +0.010 AND P >= +0.015.
Outputs: results/bundle/bundle.csv, run metrics.json.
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
OUT = HERE / 'results' / 'bundle'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'
BUN1 = ['bt_llr', 'bt_nb', 'btml_nb', 'fr_llr', 'fr_prec1']
BUNDLES = {'BUN1': BUN1,
           'BUN2': BUN1 + ['kn_w4', 'kn_max', 'kx_xiso'],
           'BUN3': BUN1 + ['kn_w4', 'kn_max', 'kx_xiso', 's2v_tan', 'fp_hubz', 'fp_learn', 'w2_ana_tan'],
           'BUN4': ['bt_llr', 'bt_nb', 'fr_llr', 'kx_xiso']}


def fmt(d):
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    return ' | '.join(f"{k} {dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] "
                      f"{dd[k]['rescues']}/{dd[k]['losses']})" for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd)


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    mi = iso_mask(q, c)
    idx = c.index[mi]
    S = pd.DataFrame(index=idx)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx', 's2v', 'fp', 'w2']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col not in S.columns]].reindex(idx))
    c_iso = c.loc[mi].reset_index(drop=True)
    S = S.reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    qid = c_iso.qid.values
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([S['fr_pub'].values, c_iso.np_likeness.values])
    base0 = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    rr0 = B.rr_per_query(qid, base0, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    rows = []
    for name, cols in BUNDLES.items():
        miss = [x for x in cols if x not in S]
        assert not miss, miss
        print(f'{name}: coverage ' + ', '.join(f'{x} {np.isfinite(S[x].values).mean():.2f}' for x in cols), flush=True)
        t1 = time.time()
        b2 = B.base_scores(q_iso, c_iso, feats_nolib, extra=np.column_stack([extra0, S[cols].values]),
                           extra_names=['fr_pub', 'np_likeness'] + cols)
        np.save(Path(B.CACHE) / f'base_isor_{name.lower()}.npy', b2)
        rr2 = B.rr_per_query(qid, b2, c_iso.is_truth.values, all_qids=q_iso.qid.values)
        d = B.paired_delta(q_iso, rr0, rr2)
        print(f'[FEAT {name}] ({time.time() - t1:.0f}s) ' + fmt(d), flush=True)
        for r in d.to_dict('records'):
            rows.append(dict(name=name, mode='feat', **r))
        # one z-blend signal: mean within-query z of the bundle (missing -> 0)
        Z = np.column_stack([np.nan_to_num(B.zscore_within(qid, S[x].values.astype(np.float64)), nan=0.0) for x in cols])
        res = B.evaluate(f'bundle_{name}_zmean', q_iso, c_iso, base0, Z.mean(1), out_dir=str(OUT))
        print(f'[ZMEAN {name}] ' + B.short(res), flush=True)
        for r in res['blend_delta']:
            rows.append(dict(name=name, mode='zmean', lam_F=res['lam_F'], **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'bundle.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

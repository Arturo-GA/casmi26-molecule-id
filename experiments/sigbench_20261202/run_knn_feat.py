"""K01 as features of the ISO+r base ("learned K01"), sigbench_20261202, 3-dic-2026.

The neighbour profile of every ISO candidate (data/signals/knn_detail.parquet) becomes extra LightGBM features of the
ISO+r base (same OOF protocol: F by identity fold, P from all F), and the OOF scores are compared with the ISO+r base
by paired bootstrap. Two exclusion settings:
  bench   the K01 neighbours as computed (query identity group and the candidate itself excluded)
  xiso    deployable: neighbours with the query's mass also removed (no backfill)
Feature sets: 'w4' (kn_w4 only), 'prof' (tan and s of the 5 closest neighbours + kn_w4, kn_max, s_max, s_mean,
n neighbours), plus 'prof+ctl' with the proximity controls (kn_ntan, kn_n5).
Outputs: results/knn_robust/feat.csv, run metrics.json.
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
OUT = HERE / 'results' / 'knn_robust'
OUT.mkdir(parents=True, exist_ok=True)
SIG = HERE / 'data' / 'signals'


def profile(D, key):
    D = D.sort_values(['qid', 'pid', 'rank'])
    w = D.tan.values ** 4
    g = pd.DataFrame({'qid': D.qid.values, 'pid': D.pid.values, 'ws': w * D.s.values, 'w': w,
                      'ts': D.tan.values * D.s.values, 's': D.s.values})
    a = g.groupby(['qid', 'pid']).agg(ws=('ws', 'sum'), w=('w', 'sum'), kmax=('ts', 'max'), smax=('s', 'max'),
                                      smean=('s', 'mean'), n=('s', 'size'))
    F = pd.DataFrame({'kn_w4': a.ws / a.w.where(a.w > 0), 'kn_max': a.kmax, 's_max': a.smax, 's_mean': a.smean,
                      'n_nb': a.n})
    D = D.copy()
    D['r'] = D.groupby(['qid', 'pid']).cumcount()
    for r in range(5):
        x = D[D.r == r].set_index(['qid', 'pid'])
        F[f'tan{r}'] = x.tan
        F[f's{r}'] = x.s
    F = F.reindex(key)
    F['n_nb'] = F.n_nb.fillna(0)
    return F


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].copy()
    fr_pub = pd.read_parquet(SIG / 'frag.parquet')['fr_pub'].reindex(c_iso.index).values
    c_iso = c_iso.reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([fr_pub, c_iso.np_likeness.values])
    base = np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy')
    chk = B.mrr_table(q_iso, c_iso, base)['mrr'].round(4).to_dict()
    print('ISO+r base', chk, flush=True)
    D = pd.read_parquet(SIG / 'knn_detail.parquet')
    ts = pd.read_parquet(HERE / 'data' / 'aux' / 'train_structs.parquet', columns=['sid', 'mass'])
    tgt = q.set_index('qid').target
    D['iso'] = np.abs(ts.set_index('sid').mass.reindex(D.sid.values).values - tgt.reindex(D.qid.values).values) < 0.01
    key = pd.MultiIndex.from_arrays([c_iso.qid.values, c_iso.pid.values])
    K = pd.read_parquet(SIG / 'knn.parquet').reindex(c.index[mi]).reset_index(drop=True)
    rr_a = B.rr_per_query(c_iso.qid.values, base, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    rows = []
    for setting, DD in [('bench', D), ('xiso', D[~D.iso])]:
        P = profile(DD, key)
        sets = {'w4': ['kn_w4'],
                'prof': ['kn_w4', 'kn_max', 's_max', 's_mean', 'n_nb'] + [f'{a}{r}' for r in range(5) for a in ('tan', 's')]}
        for fs, cols in sets.items():
            for ctl in ([False, True] if fs == 'prof' else [False]):
                X = P[cols].values.astype(np.float64)
                names = list(cols)
                if ctl:
                    X = np.column_stack([X, K.kn_ntan.values, K.kn_n5.values]); names += ['kn_ntan', 'kn_n5']
                t1 = time.time()
                b2 = B.base_scores(q_iso, c_iso, feats_nolib, extra=np.column_stack([extra0, X]),
                                   extra_names=['fr_pub', 'np_likeness'] + names)
                rr_b = B.rr_per_query(c_iso.qid.values, b2, c_iso.is_truth.values, all_qids=q_iso.qid.values)
                d = B.paired_delta(q_iso, rr_a, rr_b)
                lab = f'{setting}:{fs}' + ('+ctl' if ctl else '')
                for r in d.to_dict('records'):
                    rows.append(dict(name=lab, **r))
                dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
                print(f'[FEAT ISO+r] {lab} ({time.time() - t1:.0f}s): ' + ' | '.join(
                    f"{k} {dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] "
                    f"{dd[k]['rescues']}/{dd[k]['losses']})" for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd), flush=True)
    # proximity controls alone as features
    t1 = time.time()
    b2 = B.base_scores(q_iso, c_iso, feats_nolib, extra=np.column_stack([extra0, K.kn_ntan.values, K.kn_n5.values]),
                       extra_names=['fr_pub', 'np_likeness', 'kn_ntan', 'kn_n5'])
    rr_b = B.rr_per_query(c_iso.qid.values, b2, c_iso.is_truth.values, all_qids=q_iso.qid.values)
    d = B.paired_delta(q_iso, rr_a, rr_b)
    for r in d.to_dict('records'):
        rows.append(dict(name='ctl_only', **r))
    dd = {r['panel'] + r['scenario']: r for r in d.to_dict('records')}
    print(f'[FEAT ISO+r] ctl_only ({time.time() - t1:.0f}s): ' + ' | '.join(
        f"{k} {dd[k]['mrr_b']:.4f} ({dd[k]['delta']:+.4f} [{dd[k]['lo']:+.4f},{dd[k]['hi']:+.4f}] "
        f"{dd[k]['rescues']}/{dd[k]['losses']})" for k in ['PS2', 'F1S2', 'F2S2', 'ALL'] if k in dd), flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'feat.csv', index=False)
    json.dump({'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

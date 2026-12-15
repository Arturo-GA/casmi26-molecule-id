"""Group ablation of the BUN2 bundle (sigbench_20261202, 3-dic-2026, Enmienda 10).

Which parts of BUN2 carry the ISO+r gain? Deployment cost differs by group: K01 needs library spectra and structures
in the notebook, BT needs the fragment-tree signal code, FR is the cheapest (in-silico fragment rescoring).
  BUN2-K01  without kn_w4, kn_max, kx_xiso          (= BUN1)
  BUN2-BT   without bt_llr, bt_nb, btml_nb
  BUN2-FR   without fr_llr, fr_prec1
Each variant is compared with BUN2 trained on the same seeds (pairs (0,1) and (4,5)), and with ISO+r on the same
seeds. Descriptive rule fixed before running: a group can be left out of the deployment bundle if removing it costs
no more than 0.002 on ALL and 0.008 on P-S2 (the training-noise level) on both seed pairs.
Outputs: results/bundle/bundle_loo.csv, run metrics.json.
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
from run_bundle import BUNDLES  # noqa: E402
from run_bundle_more import fmt  # noqa: E402

RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'bundle'
SIG = HERE / 'data' / 'signals'
GROUPS = {'K01': ['kn_w4', 'kn_max', 'kx_xiso'], 'BT': ['bt_llr', 'bt_nb', 'btml_nb'], 'FR': ['fr_llr', 'fr_prec1']}
KEYS = ['PS2', 'F1S2', 'F2S2', 'ALL']


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    cols = BUNDLES['BUN2']
    assert sorted(cols) == sorted(sum(GROUPS.values(), []))
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col in set(cols) | {'fr_pub'} and col not in S]])
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].reset_index(drop=True)
    S_iso = S.loc[c.index[mi]].reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    qid = c_iso.qid.values
    feats_nolib = [f for f in feats if f not in LIB_FEATS]
    extra0 = np.column_stack([S_iso['fr_pub'].values, c_iso.np_likeness.values])
    names0 = ['fr_pub', 'np_likeness']

    def rr(score):
        return B.rr_per_query(qid, score, c_iso.is_truth.values, all_qids=q_iso.qid.values)

    def fit(cs, seeds):
        return B.base_scores(q_iso, c_iso, feats_nolib, seeds=seeds,
                             extra=np.column_stack([extra0, S_iso[cs].values]) if cs else extra0,
                             extra_names=names0 + cs)

    rows = []
    for seeds in [(0, 1), (4, 5)]:
        t1 = time.time()
        if seeds == (0, 1):
            rr_full = rr(np.load(Path(B.CACHE) / 'base_isor_bun2.npy'))
            rr_isor = rr(np.load(Path(B.CACHE) / 'base_isopub_rdkit.npy'))
        else:
            rr_full = rr(fit(cols, seeds))
            rr_isor = rr(fit([], seeds))
        tag = f's{seeds[0]}{seeds[1]}'
        for gname, gcols in GROUPS.items():
            keep = [x for x in cols if x not in gcols]
            rr_v = rr(fit(keep, seeds))
            for lab, a, b in [(f'minus_{gname}_vs_BUN2_{tag}', rr_full, rr_v), (f'minus_{gname}_vs_isor_{tag}', rr_isor, rr_v)]:
                d = B.paired_delta(q_iso, a, b)
                print(f'[LOO] {lab} ({time.time() - t1:.0f}s) ' + fmt(d, KEYS), flush=True)
                for r in d.to_dict('records'):
                    rows.append(dict(name=lab, **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'bundle_loo.csv', index=False)
    dd = {(r['name'], r['panel'] + r['scenario']): r for r in T.to_dict('records')}
    drop_ok = {g: all(dd[(f'minus_{g}_vs_BUN2_{t}', 'ALL')]['delta'] >= -0.002 and
                      dd[(f'minus_{g}_vs_BUN2_{t}', 'PS2')]['delta'] >= -0.008 for t in ['s01', 's45'])
               for g in GROUPS}
    res = dict(seconds=time.time() - t0, can_drop=drop_ok)
    json.dump(res, open(RUN_DIR / 'metrics.json', 'w'), indent=1)
    print('CAN_DROP', drop_ok, f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

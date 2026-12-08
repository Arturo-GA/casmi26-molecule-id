"""Ablation of the ISO+ base: which of the two public extras (frag_rescore score, NP-likeness) carries the gain
of base_iso -> base_iso+pub, and how the passing signals behave as LightGBM features on each base.

  base_iso            80 engine features without library features (cached)
  +np                 + np_likeness
  +fr                 + fr_pub (public frag_rescore DEFAULT_CFG, one score per candidate)
  +fr+np              = base_isopub (cached)
  +fr+np+<signal>     feature-add of the signals given in --param sigs (default fr_llr,bt_llr,bt_nb)
Paired bootstrap per panel against base_iso and against +fr+np.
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
from run_wave1 import LIB_FEATS, iso_mask  # noqa: E402

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'ablation'
OUT.mkdir(parents=True, exist_ok=True)
SIGCACHE = HERE / 'data' / 'signals'
AUX = HERE / 'data' / 'aux'
SIGS = [x for x in str(PARAMS.get('sigs', 'fr_llr,bt_llr,bt_nb')).split(',') if x]


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(AUX / 'pool_meta.parquet', columns=['pid', 'np_likeness'])
    c = c.merge(pm, on='pid', how='left')
    base_full = B.base_scores(q, c, feats)
    r = pd.Series(base_full).groupby(c.qid.values).rank(ascending=False, method='first').values
    sig_rows = (r <= 30) | iso_mask(q, c)
    S = pd.DataFrame(index=c.index[sig_rows])
    for f in ['frag', 'fp', 'bt', 'w2', 'misc', 's2v', 'btml', 'bth0', 'bth2']:
        p = SIGCACHE / f'{f}.parquet'
        if p.exists():
            S = S.join(pd.read_parquet(p))
    mi = iso_mask(q, c)
    c_iso = c.loc[mi].copy()
    S_iso = S.reindex(c_iso.index)
    c_iso = c_iso.reset_index(drop=True)
    S_iso.index = c_iso.index
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    fn = [f for f in feats if f not in LIB_FEATS]
    y = c_iso.is_truth.values
    qa = q_iso.qid.values
    bases = {'base_iso': B.base_scores(q_iso, c_iso, fn, tag='base_iso')}
    bases['+fr+np'] = np.load(Path(B.CACHE) / 'base_isopub.npy')
    np_ = c_iso.np_likeness.values.astype(np.float64)
    fr = S_iso.fr_pub.values.astype(np.float64)
    bases['+np'] = B.base_scores(q_iso, c_iso, fn, extra=np_[:, None], extra_names=['np_likeness'])
    bases['+fr'] = B.base_scores(q_iso, c_iso, fn, extra=fr[:, None], extra_names=['fr_pub'])
    for s in SIGS:
        if s not in S_iso:
            print('missing signal', s)
            continue
        ex = np.column_stack([fr, np_, S_iso[s].values.astype(np.float64)])
        bases[f'+fr+np+{s}'] = B.base_scores(q_iso, c_iso, fn, extra=ex, extra_names=['fr_pub', 'np_likeness', s])
    if len(SIGS) > 1:
        ok = [s for s in SIGS if s in S_iso]
        ex = np.column_stack([fr, np_] + [S_iso[s].values.astype(np.float64) for s in ok])
        bases['+fr+np+' + '+'.join(ok)] = B.base_scores(q_iso, c_iso, fn, extra=ex, extra_names=['fr_pub', 'np_likeness'] + ok)
    rr = {k: B.rr_per_query(c_iso.qid.values, v, y, all_qids=qa) for k, v in bases.items()}
    rows = []
    for ref in ['base_iso', '+fr+np']:
        for k in rr:
            if k == ref:
                continue
            d = B.paired_delta(q_iso, rr[ref], rr[k])
            for rec in d.to_dict('records'):
                rows.append(dict(ref=ref, variant=k, **rec))
            dd = {x['panel'] + x['scenario']: x for x in d.to_dict('records')}
            print(f'{k:28s} vs {ref:9s} ' + ' | '.join(
                f"{p} {dd[p]['mrr_b']:.4f} ({dd[p]['delta']:+.4f} [{dd[p]['lo']:+.4f},{dd[p]['hi']:+.4f}] {dd[p]['rescues']}/{dd[p]['losses']})"
                for p in ['PS2', 'F1S2', 'F2S2', 'ALL'] if p in dd), flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'ablation.csv', index=False)
    json.dump({'rows': rows, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

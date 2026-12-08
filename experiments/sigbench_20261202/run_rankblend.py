"""Rank-only tail layer simulation (how a new signal could enter the public 0.520 notebook, which only exposes
final ranked lists): score = -ln(rank_base) + lam * z(signal) inside each list, with the first `keep` ranks fixed
(keep = 0, 1 or 2; FR 3-25 in the public stack keeps 2). lam (both signs) chosen by nested CV on F identity folds,
P uses the lam chosen on all F. Views: ISO+ (isomers, base with frag_rescore + NP-likeness) and TOP (full top-30 of
the inflated base). Signals from data/signals/*.parquet given by --param sigs.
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

PARAMS = json.loads(os.environ.get('CASMI_PARAMS', '{}'))
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', HERE / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'rankblend'
OUT.mkdir(parents=True, exist_ok=True)
SIGCACHE = HERE / 'data' / 'signals'
AUX = HERE / 'data' / 'aux'
SIGS = [x for x in str(PARAMS.get('sigs', 'fr_llr,fr_prec1')).split(',') if x]
LAMS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
if int(PARAMS.get('lamx', 0)):          # wider grid for strong signals (still chosen by nested CV on F)
    LAMS = LAMS + (1.5, 2.0, 3.0)
NPL = str(PARAMS.get('npl', 'pool'))    # 'rdkit': corrected ISO+r base (no NP-likeness leak)
VIEWS = str(PARAMS.get('views', 'ISO+,TOP')).split(',')
FORM = str(PARAMS.get('form', 'log'))    # 'log': -ln(rank) + lam z(sig); 'recipz': z(1/rank) + lam z(sig) (0.520 rerank_multi form)


def rank_blend(q, c, base, sig, keep):
    qid = c.qid.values
    r = pd.Series(base).groupby(qid).rank(ascending=False, method='first').values
    s = np.asarray(sig, np.float64).copy()
    s[~np.isfinite(s)] = np.nanmedian(s) if np.isfinite(s).any() else 0.0
    zs = B.zscore_within(qid, s)
    qinfo = q.set_index('qid')
    fold_q, panel_q = qinfo.grp_fold, qinfo.panel
    allr = {}
    zr = B.zscore_within(qid, 1.0 / r)
    for lam in LAMS + tuple(-x for x in LAMS[1:]):
        sc = (zr if FORM == 'recipz' else -np.log(r)) + lam * zs
        if keep:
            sc = np.where(r <= keep, 1e6 - r, sc)
        allr[lam] = B.rr_per_query(qid, sc, c.is_truth.values, all_qids=q.qid.values)
    F = panel_q[panel_q != 'P'].index
    chosen = pd.Series(0.0, index=q.qid.values)
    for k in range(5):
        trq = [i for i in F if fold_q[i] != k]; teq = [i for i in F if fold_q[i] == k]
        chosen.loc[teq] = max(allr, key=lambda l: allr[l].reindex(trq).mean())
    lamF = max(allr, key=lambda l: allr[l].reindex(F).mean())
    chosen.loc[panel_q[panel_q == 'P'].index] = lamF
    rr = pd.Series({i: allr[chosen[i]][i] for i in q.qid.values})
    return rr, allr[0.0], lamF, {l: float(v.reindex(panel_q[panel_q == 'P'].index).mean()) for l, v in allr.items()}


def main():
    t0 = time.time()
    q, c, feats = B.load()
    pm = pd.read_parquet(AUX / 'pool_meta.parquet', columns=['pid', 'np_likeness'])
    c = c.merge(pm, on='pid', how='left')
    base = B.base_scores(q, c, feats)
    mt = topk_mask(c, base, 30)
    mi = iso_mask(q, c)
    sig_rows = mt | mi
    S = pd.DataFrame(index=c.index[sig_rows])
    for f in ['frag', 'fp', 'chem', 'w2', 'bt', 'flav', 'misc', 's2v', 'btml', 'bth0', 'bth2', 'knn', 'knnx']:
        p = SIGCACHE / f'{f}.parquet'
        if p.exists():
            S = S.join(pd.read_parquet(p))
    c_iso = c.loc[mi].reset_index(drop=True)
    S_iso = S.reindex(c.index[mi]).reset_index(drop=True)
    q_iso = q[q.qid.isin(set(c_iso.qid))].copy()
    base_isop = np.load(Path(B.CACHE) / ('base_isopub_rdkit.npy' if NPL == 'rdkit' else 'base_isopub.npy'))
    base_iso = np.load(Path(B.CACHE) / 'base_iso.npy')
    plus = 'ISO+r' if NPL == 'rdkit' else 'ISO+'
    c_top = c.loc[mt].reset_index(drop=True)
    S_top = S.reindex(c.index[mt]).reset_index(drop=True)
    base_top = base[mt]
    rows = []
    for name in SIGS:
        for view, qq, cc, bb, ss in [('ISO', q_iso, c_iso, base_iso, S_iso), (plus, q_iso, c_iso, base_isop, S_iso),
                                     ('TOP', q, c_top, base_top, S_top)]:
            if view.rstrip('r') not in VIEWS or name not in ss:
                continue
            for keep in (0, 1, 2):
                rr, rr0, lamF, byP = rank_blend(qq, cc, bb, ss[name].values, keep)
                d = B.paired_delta(qq, rr0, rr)
                dd = {x['panel'] + x['scenario']: x for x in d.to_dict('records')}
                for rec in d.to_dict('records'):
                    rows.append(dict(view=view, name=name, keep=keep, lamF=lamF, **rec))
                print(f'[{view} keep{keep}] {name:10s} lamF {lamF:+.2f} ' + ' | '.join(
                    f"{p} {dd[p]['mrr_a']:.4f}->{dd[p]['mrr_b']:.4f} ({dd[p]['delta']:+.4f} [{dd[p]['lo']:+.4f},{dd[p]['hi']:+.4f}] "
                    f"{dd[p]['rescues']}/{dd[p]['losses']})" for p in ['PS2', 'PS1', 'F1S2', 'F2S2', 'ALL'] if p in dd), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"rankblend_{PARAMS.get('out', 'main')}.csv", index=False)
    json.dump({'rows': rows, 'seconds': time.time() - t0}, open(RUN_DIR / 'metrics.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

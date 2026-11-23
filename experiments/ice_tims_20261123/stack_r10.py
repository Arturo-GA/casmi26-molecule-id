"""ICE-TIMS: do the documentation rule at leader level (DOCLEAD, rule F of P17) and the forward-model tail layer
(FM-TAIL) add up on the R10 real lists?  Replay of the public final layer as in P17 (leader = argmax of
1/(3+b) + 0.25/(3+n); the rest by 1/(3+b) + 0.75/(3+n) + 0.12*pop/20), then the tail fusion on the resulting list.

    .venv\\Scripts\\python.exe -X utf8 stack_r10.py        (from this folder)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score import R10, RES, ci, lists_of, load, rerank

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exactmass_prod_20261121'))
import p17_r10_pop as P17  # noqa: E402
import rankfuse as RF  # noqa: E402


def main():
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet',
                         columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'library_max', 'neural_score', 'ice', 'gl'])
    ptab = pd.read_csv(P17.EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'src_spectral_library']).groupby('inchikey14').max()
    pool = ptab['pop']
    allk = set(ev.metric_key.astype(str)) | {d['key'] for d in labels.values()}
    ev['pop_pool'] = pool.reindex(ev.metric_key.values).values
    tier = P17.tier_pop(allk - set(pool.index))
    ev['in_pool'] = ev.pop_pool.notna()
    ev['has_ref'] = ptab['src_spectral_library'].reindex(ev.metric_key.values).fillna(0).values > 0
    ev['pop_all'] = ev.pop_pool.fillna(ev.metric_key.map(tier))
    ev['has_ref'] = ev.has_ref.values | (~ev.in_pool.values & ev.metric_key.isin(set(P17.TIER_SPEC)).values)
    L = lists_of(load(['a_n25_ft3']))
    tims = {}
    csv_keys = {}
    for m, (v, sm) in L.items():
        ks = [keys.get(s) for s in sm]
        csv_keys[m] = ks
        for k, x in zip(ks, v):
            if k is not None and np.isfinite(x):
                tims[(m, k)] = max(float(x), tims.get((m, k), -np.inf))
    rows = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        g = g.sort_values('baseline_rank', kind='stable')
        b = np.arange(1, len(g) + 1, dtype=float)
        n = RF.stable_rank(RF.zscore(g.neural_score.values.astype(float))).astype(float)
        src = g.pop_all.values.astype(float)
        t = np.flatnonzero(g.metric_key.values == labels[mid]['key'])
        gl, ic = g.gl.values.astype(float), g.ice.values.astype(float)
        rows.append(dict(mid=mid, conf=labels[mid]['split'] == 'confirmation', b=b, n=n, pop=np.nan_to_num(src, nan=0.0), known=np.isfinite(src),
                         has_ref=g.has_ref.values.astype(bool), ti=int(t[0]) if len(t) else -1, lib=float(g.library_max.max()),
                         key=g.metric_key.values, tims=np.array([tims.get((mid, k), np.nan) for k in g.metric_key.values], float),
                         glice=np.where(np.isfinite(gl), gl, ic)))

    def leader(r, mu):
        b, n, pop = r['b'], r['n'], r['pop']
        lead_pub = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
        if mu is None or r['lib'] >= 0.78 or not r['known'][lead_pub]:
            return lead_pub
        s = 1 / (3 + b) + 0.25 / (3 + n) + mu * pop / 20.0
        s = np.where(r['known'], s, -np.inf)
        keep = s[lead_pub]
        s = np.where(r['has_ref'], -np.inf, s)
        s[lead_pub] = keep
        s = np.where(b <= 5, s, -np.inf)
        s[lead_pub] = keep
        return int(np.argmax(s))

    def order(r, mu):
        lead = leader(r, mu)
        rest = 1 / (3 + r['b']) + 0.75 / (3 + r['n']) + 0.12 * r['pop'] / 20.0
        idx = [i for i in np.argsort(-rest, kind='stable') if i != lead]
        return np.array([lead] + idx)

    def voter(r, o, kind):
        a, c = r['tims'][o], r['glice'][o]
        if kind == 'tims':
            return a
        if kind == 'pipe':
            return c
        ra, rc = pd.Series(a).rank().to_numpy(), pd.Series(c).rank().to_numpy()
        return np.where(np.isfinite(ra) & np.isfinite(rc), (ra + rc) / 2, np.where(np.isfinite(ra), ra, np.nan))

    def rr(r, mu, fm=None, n=10, w=0.5):
        o = order(r, mu)
        if fm:
            o = o[rerank(voter(r, o, fm), n, w, 'safe')]
        if r['ti'] < 0:
            return 0.0
        return 1.0 / (int(np.flatnonzero(o == r['ti'])[0]) + 1)

    conf = np.array([r['conf'] for r in rows])
    same = sum(list(r['key'][order(r, None)]) == csv_keys[r['mid']][:len(r['key'])] for r in rows)
    A = np.array([rr(r, None) for r in rows])
    print(f'replay of the public final layer: MRR {A.mean():.4f} (the csv scores 0.4328); lists identical to the csv: {same}/{len(rows)}')
    out = {'reference_A': float(A.mean()), 'identical_to_csv': int(same)}
    arms = [('FM-TAIL afinado', None, 'tims', 10), ('FM-TAIL pipeline', None, 'pipe', 25), ('FM-TAIL ambos', None, 'both', 10),
            ('DOCLEAD F mu 0.5', 0.5, None, 0), ('DOCLEAD F + FM-TAIL afinado', 0.5, 'tims', 10), ('DOCLEAD F + FM-TAIL pipeline', 0.5, 'pipe', 25),
            ('DOCLEAD F + FM-TAIL ambos', 0.5, 'both', 10), ('DOCLEAD F + FM-TAIL ambos N25', 0.5, 'both', 25)]
    for name, mu, fm, n in arms:
        v = np.array([rr(r, mu, fm, n) for r in rows])
        d = v - A
        moved = sum(leader(r, mu) != leader(r, None) for r in rows)
        res = dict(delta=float(d.mean()), ci=ci(d), conf=float(d[conf].mean()), ci_conf=ci(d[conf]), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()),
                   leaders_moved=int(moved), top1=int((v == 1).sum()), top1_base=int((A == 1).sum()))
        out[name] = res
        print(f"  {name:32s} | {res['delta']:+.4f} [{res['ci'][0]:+.4f},{res['ci'][1]:+.4f}] | confirmation {res['conf']:+.4f} [{res['ci_conf'][0]:+.4f},{res['ci_conf'][1]:+.4f}] "
              f"| up/down {res['up']}/{res['down']} | leaders moved {moved} | top1 {res['top1_base']}->{res['top1']}")
    (RES / 'stack_r10.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

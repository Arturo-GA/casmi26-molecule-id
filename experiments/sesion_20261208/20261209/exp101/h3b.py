"""EXP101 H-3b: popularity prior as a rank column on ranks 2-25 only (rank 1 kept): s_i = -log(1+i) + w * z(log pop).
Missing prior = list minimum. Evaluated on the 294 replays and the 250 NP (0.531 lists); bootstrap CI of dMRR.
Control: the prior column permuted within each list (same values, random assignment)."""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results/replay_ranked.csv', 'p294'),
        'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results/replay_ranked.csv', 'p294'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results/replay_ranked.csv', 'p294'),
        'np250': ('exp92', 'exp92/np_out/submission_base0531.csv', 'np250'),
        'mfsa': ('exp29', 'exp87/p63_out/submission_base0531.csv', 'p63_holdout'),
        'mycoext': ('exp83/panel', 'exp87/p63_out/submission_base0531.csv', 'p63_holdout')}
WS = [0.2, 0.3, 0.5, 0.7, 1.0]


@lru_cache(None)
def mk(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def rerank(ks, p, w):
    K = len(ks)
    v = np.array(p, dtype=float)
    if np.isfinite(v).sum() < 2:
        return ks
    v[~np.isfinite(v)] = np.nanmin(v[np.isfinite(v)])
    sd = v.std()
    z = (v - v.mean()) / sd if sd > 1e-9 else np.zeros(K)
    sc = -np.log1p(np.arange(K)) + w * z
    order = [0] + list(1 + np.argsort(-sc[1:], kind='stable'))
    return [ks[i] for i in order]


def main():
    pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                      usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    rng = np.random.default_rng(9001)
    rows = []
    for name, (ld, lf, grp) in SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
        for mid, s in pd.read_csv(ROOT / lf, dtype=str, keep_default_na=False).itertuples(index=False):
            if mid not in lab:
                continue
            ks = [mk(x) for x in s.split(';')[:25]]
            t = lab[mid]
            p = [pop.get(k, np.nan) if k else np.nan for k in ks]
            pp = list(rng.permutation(p))
            rr = lambda L: 1 / (L.index(t) + 1) if t in L else 0.0  # noqa: E731
            rec = dict(group=grp, mid=mid, base=rr(ks))
            for w in WS:
                rec[f'w{w}'] = rr(rerank(ks, p, w))
                rec[f'perm_w{w}'] = rr(rerank(ks, pp, w))
            rows.append(rec)
    X = pd.DataFrame(rows)
    res = {}
    for g, x in X.groupby('group'):
        r = {'n': len(x), 'mrr_base': round(x.base.mean(), 4)}
        for c in [c for c in X.columns if c.startswith('w') or c.startswith('perm')]:
            d = (x[c] - x.base).to_numpy()
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            r[c] = dict(dmrr=round(float(d.mean()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                        up=int((d > 0).sum()), down=int((d < 0).sum()))
        res[g] = r
    Path(__file__).with_name('h3b.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""P15 (exploratory): z-average ensembles of HR variants on the own bench (B1) and on the panel against A+B (B2).

Each argument is one member list joined by '+', for example  P2h_list_k127_aug_e4+P14h_multi_k127_aug_e4 .
Scores are standardised over the candidates of each query and averaged over the members.

    .venv/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p15_ensemble.py COMBO [COMBO ...]
Output: results/p15_ensemble.json (merged across calls), table on stdout. The FIRST combo is the paired reference.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import rankfuse as RF  # noqa: E402
from s3_fuse import hsplit  # noqa: E402

LAMS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def main():
    combos = sys.argv[1:]
    members = sorted({m for c in combos for m in c.split('+')})
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    qv = pairs.q.values
    bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
    seg = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
    cnt = np.bincount(seg)
    for m in members:                                    # per-query z-score of every member
        s = np.load(OUT / f'{m}_pairs.npy').astype(np.float64)
        mu = np.bincount(seg, s) / cnt
        sd = np.sqrt(np.maximum(np.bincount(seg, s * s) / cnt - mu * mu, 0))
        pairs[m] = (s - mu[seg]) / np.where(sd[seg] > 1e-9, sd[seg], 1.0)
    for c in combos:
        pairs[c] = pairs[c.split('+')].mean(1)
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)

    def bench_rr(col):
        d = pairs[['q', 'is_true']].copy()
        d['s'] = pairs[col].values
        d['t'] = d[d.is_true].set_index('q').s.reindex(d.q.values).values
        g = d.assign(n_gt=d.s > d.t + 1e-9, n_eq=(d.s - d.t).abs() <= 1e-9).groupby('q')[['n_gt', 'n_eq']].sum()
        rank = 1 + g.n_gt + (g.n_eq - 1) / 2
        return pd.Series(np.where(rank <= 25, 1 / rank, 0.0), index=g.index)

    res = {}
    rr_b1 = {c: bench_rr(c) for c in combos}
    print('own bench B1 (MRR@25 / top-1; paired difference against the first combo, half B and NP)')
    for c in combos:
        r = {}
        for k in ('B', 'NP'):
            idx = half.index[half == k].intersection(rr_b1[c].index)
            a, b = rr_b1[c].reindex(idx).values, rr_b1[combos[0]].reindex(idx).values
            d, ci = RF.paired_ci(a - b)
            r[k] = dict(n=int(len(idx)), mrr=float(a.mean()), top1=float((a == 1).mean()), delta=d, ci95=ci)
        res[c] = dict(b1=r)
        print(f"  {c[:60]:60s} E180-B {r['B']['mrr']:.4f}/{r['B']['top1']:.3f} ({r['B']['delta']:+.4f} [{r['B']['ci95'][0]:+.4f},{r['B']['ci95'][1]:+.4f}])"
              f" | NP {r['NP']['mrr']:.4f}/{r['NP']['top1']:.3f} ({r['NP']['delta']:+.4f} [{r['NP']['ci95'][0]:+.4f},{r['NP']['ci95'][1]:+.4f}])")
    # panel B2 against the public A+B scores
    p = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    p['molecule'] = sm.inchikey14.values[p.q.values]
    p['scorer_key'] = ukey[p.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full', 'ab_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)[['fold0_full', 'ab_full']].max()
    e = e.merge(p.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key'] + combos], on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    groups = [g for _, g in e.groupby('molecule', sort=True)]

    def rr_scores(fn):
        out = []
        for g in groups:
            s = np.asarray(fn(g), float)
            t = s[g.is_true.values][0]
            rank = 1 + (s > t + 1e-12).sum() + ((np.abs(s - t) <= 1e-12).sum() - 1) / 2
            out.append(1 / rank if rank <= 25 else 0.0)
        return np.array(out)

    z = RF.zscore
    ab = rr_scores(lambda g: g.ab_full.values)
    print(f'panel B2 n={len(groups)}: A+B alone {ab.mean():.4f}/{(ab == 1).mean():.3f}')
    ref = rr_scores(lambda g: g[combos[0]].values)
    for c in combos:
        alone = rr_scores(lambda g: g[c].values)
        d_ref, ci_ref = RF.paired_ci(alone - ref)
        d_ab, ci_ab = RF.paired_ci(alone - ab)
        rr = {lam: rr_scores(lambda g: z(g.ab_full.values) + lam * z(g[c].values)) for lam in LAMS}
        cv = []
        for rep in range(20):
            perm = np.random.default_rng(100 + rep).permutation(len(groups))
            dl = np.zeros(len(groups))
            for f in range(5):
                te = perm[f::5]
                trn = np.setdiff1d(perm, te)
                best = max(LAMS, key=lambda L: rr[L][trn].mean())
                dl[te] = rr[best][te] - ab[te]
            cv.append(dl)
        d_cf, ci_cf = RF.paired_ci(np.mean(cv, axis=0))
        bl = max(LAMS, key=lambda L: rr[L].mean())
        res[c]['b2'] = dict(alone=float(alone.mean()), top1=float((alone == 1).mean()), vs_first=dict(delta=d_ref, ci95=ci_ref),
                            vs_ab=dict(delta=d_ab, ci95=ci_ab), ab_plus=dict(best_lambda=bl, mrr=float(rr[bl].mean()), top1=float((rr[bl] == 1).mean()),
                                                                             crossfit_delta=d_cf, crossfit_ci=ci_cf))
        print(f"  {c[:60]:60s} alone {alone.mean():.4f}/{(alone == 1).mean():.3f} (vs first {d_ref:+.4f} [{ci_ref[0]:+.4f},{ci_ref[1]:+.4f}]; vs A+B {d_ab:+.4f} [{ci_ab[0]:+.4f},{ci_ab[1]:+.4f}])"
              f" | A+B + lam*x: {rr[bl].mean():.4f}/{(rr[bl] == 1).mean():.3f} crossfit {d_cf:+.4f} [{ci_cf[0]:+.4f},{ci_cf[1]:+.4f}]")
    path = OUT / 'p15_ensemble.json'
    allres = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    allres.update(res)
    path.write_text(json.dumps(allres, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""P13: HR against the public A+B checkpoints on the natural-product panel (protocol addendum P13).
Same candidate union as p2_eval.py; base scorers = cached public scores: fold0_full (fold-safe FPNet, never saw the
panel) and ab_full (public checkpoints A+B, the ones the notebook's kit runs).

    .venv\\Scripts\\python.exe -I -B experiments\\exactmass_prod_20261121\\p13_panel_ab.py NAME [NAME ...]
Output: results/p13_panel_ab.json, table on stdout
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
import rankfuse as RF  # noqa: E402

LAMS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
BASES = ['fold0_full', 'ab_full', 'fold0_partial', 'ab_partial']


def main():
    names = sys.argv[1:]
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    for n in names:
        pairs[n] = np.load(OUT / f'{n}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=BASES)
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)[BASES].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key'] + names],
                on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    groups = [g for _, g in e.groupby('molecule', sort=True)]
    print('panel molecules', len(groups), 'mean candidates', round(len(e) / len(groups), 1))

    def rr_scores(fn):
        out = []
        for g in groups:
            s = np.asarray(fn(g), float)
            t = s[g.is_true.values][0]
            rank = 1 + (s > t + 1e-12).sum() + ((np.abs(s - t) <= 1e-12).sum() - 1) / 2
            out.append(1 / rank if rank <= 25 else 0.0)
        return np.array(out)

    def crossfit(base_fn, add_fn):
        rr = {lam: rr_scores(lambda g: base_fn(g) + lam * add_fn(g)) for lam in LAMS}
        base = rr[0.0]
        cv = []
        for rep in range(20):
            perm = np.random.default_rng(100 + rep).permutation(len(groups))
            dl = np.zeros(len(groups))
            for f in range(5):
                te = perm[f::5]
                trn = np.setdiff1d(perm, te)
                best = max(LAMS, key=lambda L: rr[L][trn].mean())
                dl[te] = rr[best][te] - base[te]
            cv.append(dl)
        dd, ci = RF.paired_ci(np.mean(cv, axis=0))
        bl = max(LAMS, key=lambda L: rr[L].mean())
        return dict(base_mrr=float(base.mean()), base_top1=float((base == 1).mean()), best_lambda=bl, best_mrr=float(rr[bl].mean()),
                    best_top1=float((rr[bl] == 1).mean()), crossfit_delta=dd, crossfit_ci=ci,
                    up_down_best=[int((rr[bl] > base + 1e-9).sum()), int((rr[bl] < base - 1e-9).sum())])

    z = RF.zscore
    res = {'n': len(groups), 'mean_candidates': float(len(e) / len(groups)), 'alone': {}}
    for c in BASES + names:
        a = rr_scores(lambda g: g[c].values)
        res['alone'][c] = dict(mrr=float(a.mean()), top1=float((a == 1).mean()), ci95=RF.paired_ci(a)[1])
        print(f'{c:26s} alone MRR {a.mean():.4f} top1 {(a == 1).mean():.3f}')
    ab_vs_f0 = RF.paired_ci(rr_scores(lambda g: g.ab_full.values) - rr_scores(lambda g: g.fold0_full.values))
    res['ab_full_minus_fold0_full'] = dict(delta=ab_vs_f0[0], ci95=ab_vs_f0[1])
    print(f'A+B minus fold-safe (alone): {ab_vs_f0[0]:+.4f} [{ab_vs_f0[1][0]:+.4f},{ab_vs_f0[1][1]:+.4f}]')
    for n in names:
        hr_vs_ab = RF.paired_ci(rr_scores(lambda g: g[n].values) - rr_scores(lambda g: g.ab_full.values))
        print(f'{n} minus A+B (alone): {hr_vs_ab[0]:+.4f} [{hr_vs_ab[1][0]:+.4f},{hr_vs_ab[1][1]:+.4f}]')
        r = {'hr_minus_ab_alone': dict(delta=hr_vs_ab[0], ci95=hr_vs_ab[1])}
        for label, base_fn in (('fold0_full', lambda g: z(g.fold0_full.values)), ('ab_full', lambda g: z(g.ab_full.values)),
                               ('ab_full + fold0_full', lambda g: z(g.ab_full.values) + z(g.fold0_full.values))):
            c = crossfit(base_fn, lambda g: z(g[n].values))
            r[label] = c
            print(f"   {label:22s} {c['base_mrr']:.4f}/{c['base_top1']:.3f} + lam*z({n}) best lam {c['best_lambda']}: {c['best_mrr']:.4f}/{c['best_top1']:.3f} "
                  f"| crossfit {c['crossfit_delta']:+.4f} [{c['crossfit_ci'][0]:+.4f},{c['crossfit_ci'][1]:+.4f}] up/down {c['up_down_best']}")
        res[n] = r
    (OUT / 'p13_panel_ab.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

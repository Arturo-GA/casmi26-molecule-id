"""P6: paired comparison of model variants (and of their z-average) on the natural-product panel gate.

For each named bench run and for the average of the per-molecule z-scores of all of them:
  alone;  FPNet + lambda*z (lambda cross-fitted);  in the neural slot of the public consensus with the adopted
  mix (kit 1/3 + x 2/3, rule .25/.75).  Paired differences against the FIRST name, bootstrap CI.

    .venv/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p6_compare.py NAME_A NAME_B [...]
Output: results/p6_compare_<names>.json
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

LAMS = [0.0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def main():
    names = sys.argv[1:]
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'c', 'SPEC_KIT'])
    for n in names:
        pairs[n] = np.load(OUT / f'{n}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)['fold0_full'].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'SPEC_KIT'] + names],
                on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])]
    groups = []
    for _, g in e.groupby('molecule', sort=True):
        g = g.sort_values('fold0_full', ascending=False, kind='stable')
        z = {n: RF.zscore(g[n].values) for n in names}
        z['AVERAGE'] = np.mean([z[n] for n in names], axis=0)
        groups.append((RF.zscore(g.fold0_full.values), RF.zscore(g.SPEC_KIT.values), z, int(np.flatnonzero(g.is_true.values)[0])))
    cols = names + ['AVERAGE']

    def rr_by_score(s, ti):
        rank = 1 + (s > s[ti] + 1e-12).sum() + ((np.abs(s - s[ti]) <= 1e-12).sum() - 1) / 2
        return 1 / rank if rank <= 25 else 0.0

    base = np.array([rr_by_score(zf, ti) for zf, zk, z, ti in groups])
    res, alone, fuse, slot = {'n': len(groups), 'fpnet_alone': float(base.mean())}, {}, {}, {}
    for c in cols:
        alone[c] = np.array([rr_by_score(z[c], ti) for zf, zk, z, ti in groups])
        by = {L: np.array([rr_by_score(zf + L * z[c], ti) for zf, zk, z, ti in groups]) for L in LAMS}
        cv = []
        for rep in range(20):
            perm = np.random.default_rng(100 + rep).permutation(len(groups))
            out = np.zeros(len(groups))
            for f in range(5):
                te = perm[f::5]
                trn = np.setdiff1d(perm, te)
                out[te] = by[max(LAMS, key=lambda L: by[L][trn].mean())][te]
            cv.append(out)
        fuse[c] = np.mean(cv, axis=0)
        slot[c] = np.array([RF.rr_at25(RF.leader_safe_order(zk / 3 + 2 * z[c] / 3), ti) for zf, zk, z, ti in groups])
    ref = cols[0]
    print(f"panel n={len(groups)}  FPNet alone {base.mean():.4f}")
    for c in cols:
        row = {}
        line = f'{c:26s}'
        for label, tab in (('alone', alone), ('FPNet+x (crossfit)', fuse), ('in slot 1/3-2/3', slot)):
            m = float(tab[c].mean())
            dv, ci = RF.paired_ci(tab[c] - tab[ref])
            row[label] = dict(mrr=m, top1=float((tab[c] == 1).mean()), delta_vs_first=dv, ci95=ci)
            line += f' | {label}: {m:.4f}' + ('' if c == ref else f' ({dv:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}])')
        res[c] = row
        print(line)
    (OUT / f"p6_compare_{'+'.join(names)}.json").write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

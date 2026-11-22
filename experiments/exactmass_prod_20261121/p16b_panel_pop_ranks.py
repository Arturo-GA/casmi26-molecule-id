"""P16b (exploratory, follows P16): the leader-level documentation prior in the RANK units of the public final layer.

Panel B2. Proxy of the pipeline's order for a molecule it has not seen: base rank b = rank by the public A+B score,
neural rank n = rank by the HR model. Reference = public rule: leader = argmax 1/(3+b) + 0.25/(3+n), locked; ranks
2-25 by 1/(3+b) + 0.75/(3+n) + 0.12*pop/20. Variant: the leader is argmax 1/(3+b) + 0.25/(3+n) + mu*pop/20 among the
first K of the base order. Gives the scale of mu and K for a probe; it does not measure the real pipeline.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p16b_panel_pop_ranks.py HR_NAME
Output: results/p16b_panel_pop_ranks.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402

MUS = [0.0, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0]
KS = [2, 3, 5, 10, 25]


def main():
    name = sys.argv[1]
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true'])
    pairs['HR'] = np.load(OUT / f'{name}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    ids = pd.read_parquet(EXT / 'fold_safe_fpnet_meta' / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'fold_safe_fpnet_meta' / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['ab_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)[['ab_full']].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'HR']], on=['molecule', 'scorer_key'], how='inner')
    pop = pd.read_csv(EXT / 'pubchem_popularity_prior' / 'pool_popularity.csv', usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max()
    e['pop'] = pop.reindex(e.scorer_key.values).fillna(0.0).values
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    rows = []
    for _, g in e.groupby('molecule', sort=True):
        b = RF.stable_rank(g.ab_full.values).astype(float)
        n = RF.stable_rank(g.HR.values).astype(float)
        rows.append((b, n, g['pop'].values.astype(float), int(np.flatnonzero(g.is_true.values)[0])))

    def rr(mu, k):
        out, moved, right, wrong = [], 0, 0, 0
        for b, n, pop, ti in rows:
            lead_pub = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
            s = 1 / (3 + b) + 0.25 / (3 + n) + mu * pop / 20.0
            s = np.where((b <= k) | (np.arange(len(b)) == lead_pub), s, -np.inf)
            lead = int(np.argmax(s))
            moved += lead != lead_pub
            right += (lead != lead_pub) and ti == lead
            wrong += (lead != lead_pub) and ti == lead_pub
            if ti == lead:
                out.append(1.0)
                continue
            rest = 1 / (3 + b) + 0.75 / (3 + n) + 0.12 * pop / 20.0
            m = np.ones(len(b), bool)
            m[lead] = False
            rank = 2 + int((rest[m] > rest[ti] + 1e-12).sum())
            out.append(1.0 / rank if rank <= 25 else 0.0)
        return np.array(out), moved, right, wrong

    ref, _, _, _ = rr(0.0, 25)
    print(f'panel n={len(rows)} | reference (public rule on the A+B / HR proxy): MRR {ref.mean():.4f} top-1 {(ref == 1).mean():.3f}')
    res = {'n': len(rows), 'reference': dict(mrr=float(ref.mean()), top1=float((ref == 1).mean())), 'grid': {}}
    for k in KS:
        for mu in MUS[1:]:
            v, moved, right, wrong = rr(mu, k)
            dd, ci = RF.paired_ci(v - ref)
            res['grid'][f'K {k} | mu {mu}'] = dict(mrr=float(v.mean()), top1=float((v == 1).mean()), delta=dd, ci95=ci, moved=int(moved), right=int(right), wrong=int(wrong))
            print(f'  first {k:2d} of the base order, mu {mu:<5} | MRR {v.mean():.4f} top-1 {(v == 1).mean():.3f} | delta {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | '
                  f'leaders moved {moved:3d} right {right:3d} wrong {wrong:3d}')
    (OUT / 'p16b_panel_pop_ranks.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

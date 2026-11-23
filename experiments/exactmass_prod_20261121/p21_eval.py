"""P21 (evaluation): the documentation rule on 23 393 molecules the validation model never saw.

Base order = the HR model's own ranking of the +-10 ppm window (a stand-in for a pipeline that has not seen the
molecule). Rule, in the rank units of the public final layer: the leader is the HR top; a documented candidate without
the public spectral-library flag among the first K may take the lead when 1/(3+b) + 0.25/(3+b) + mu*pop/20 beats the
leader's. Grid of mu and K selected on one half of the queries (hash of the key) and reported on the other half.
Strata on the ANSWER: natural product or not, documentation level, spectral-library flag, number of libraries.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p21_eval.py
Output: results/p21_eval.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'pubchem_popularity_prior'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402

MUS = [0.12, 0.25, 0.5, 1.0, 2.0]
KS = [2, 3, 5, 10]


def main():
    pairs = pd.read_parquet(OUT / 'p21_pairs.parquet')
    q = pd.read_parquet(OUT / 'p21_queries.parquet').set_index('q')
    pool = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'np_coconut', 'np_lotus', 'src_spectral_library']).groupby('inchikey14').max()
    pairs['pop'] = pool['pop'].reindex(pairs.key.values).values
    pairs['known'] = pairs['pop'].notna().values
    pairs['flag'] = pool.src_spectral_library.reindex(pairs.key.values).fillna(0).values > 0
    pairs['pop'] = pairs['pop'].fillna(0.0)
    isnp = ((pool.np_coconut > 0) | (pool.np_lotus > 0))
    pairs = pairs.sort_values(['q', 'hr'], ascending=[True, False], kind='stable').reset_index(drop=True)
    bounds = np.r_[0, np.flatnonzero(np.diff(pairs.q.values)) + 1, len(pairs)]
    qs = pairs.q.values[bounds[:-1]]
    P, KN, FL, TR = pairs['pop'].values, pairs.known.values, pairs.flag.values, pairs.is_true.values
    rows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        ti = int(np.flatnonzero(TR[a:b])[0])
        rows.append((P[a:b], KN[a:b], FL[a:b], ti))
    keys = q.key.reindex(qs).values
    half = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 for k in keys])
    t_pop = np.array([r[0][r[3]] for r in rows])
    t_known = np.array([r[1][r[3]] for r in rows])
    t_flag = np.array([r[2][r[3]] for r in rows])
    t_np = isnp.reindex(keys).fillna(False).values.astype(bool)
    nlib = q.n_libs_total.reindex(qs).values
    ncand = np.array([len(r[0]) for r in rows])
    base = np.array([1.0 / (r[3] + 1) if r[3] < 25 else 0.0 for r in rows])
    print(f'queries {len(rows)} | median candidates {np.median(ncand):.0f} | answers with a documentation record {t_known.mean():.3f} | natural products {int(t_np.sum())} '
          f'| answers with the spectral-library flag {int(t_flag.sum())}')
    print(f'HR alone: MRR {base.mean():.4f} top-1 {(base == 1).mean():.3f} | natural products {base[t_np].mean():.4f} / {(base[t_np] == 1).mean():.3f}')

    def rule(mu, k, no_flag=True):
        d = np.zeros(len(rows))
        moved = np.zeros(len(rows), bool)
        right = np.zeros(len(rows), bool)
        wrong = np.zeros(len(rows), bool)
        for i, (pop, known, flag, ti) in enumerate(rows):
            if not known[0]:
                continue
            n = min(len(pop), k)
            b = np.arange(1, n + 1, dtype=float)
            s = 1.25 / (3 + b) + mu * pop[:n] / 20.0
            ok = known[:n] & (~flag[:n] if no_flag else True)
            ok[0] = True
            s = np.where(ok, s, -np.inf)
            lead = int(np.argmax(s))
            if lead == 0:
                continue
            moved[i] = True
            # the old leader goes to rank 2, the rest keeps its order
            if ti == lead:
                new = 1.0
                right[i] = True
            elif ti == 0:
                new = 0.5
                wrong[i] = True
            else:
                pos = ti + 1 if ti > lead else ti + 2          # everything above the promoted one shifts down by one
                new = 1.0 / pos if pos <= 25 else 0.0
            d[i] = new - base[i]
        return d, moved, right, wrong

    res = {'n': len(rows), 'hr_alone': dict(mrr=float(base.mean()), top1=float((base == 1).mean()), np_mrr=float(base[t_np].mean()))}
    c2 = ~t_flag & t_known                                 # class-2-like: the answer carries no spectral-library flag
    strata = {'all': np.ones(len(rows), bool), 'answer without the flag (class-2-like)': c2, 'answer with the flag': t_flag,
              'class-2-like natural products': c2 & t_np, 'class-2-like, not natural products': c2 & ~t_np,
              'class-2-like, answer pop < 3': c2 & (t_pop < 3), 'class-2-like, pop 3-5': c2 & (t_pop >= 3) & (t_pop < 5),
              'class-2-like, pop 5-8': c2 & (t_pop >= 5) & (t_pop < 8), 'class-2-like, pop 8-12': c2 & (t_pop >= 8) & (t_pop < 12),
              'class-2-like, pop >= 12': c2 & (t_pop >= 12), 'class-2-like, one library only': c2 & (nlib == 1),
              'class-2-like, >= 20 candidates': c2 & (ncand >= 20)}
    grid = {}
    for k in KS:
        for mu in MUS:
            grid[(mu, k)] = rule(mu, k)
    print('grid on the class-2-like queries (delta MRR | leaders moved | right / wrong):')
    for k in KS:
        line = []
        for mu in MUS:
            d, mv, rt, wr = grid[(mu, k)]
            line.append(f'mu {mu}: {d[c2].mean():+.4f} {int(mv[c2].sum())} {int(rt[c2].sum())}/{int(wr[c2].sum())}')
        print(f'  K {k:2d} | ' + ' | '.join(line))
    sel = max(grid, key=lambda g: grid[g][0][c2 & (half == 0)].mean())
    d, mv, rt, wr = grid[sel]
    te = c2 & (half == 1)
    dd, ci = RF.paired_ci(d[te])
    print(f'selected on half 0 (class-2-like): mu {sel[0]}, K {sel[1]} -> half 1: {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}], moved {int(mv[te].sum())}, right {int(rt[te].sum())}, wrong {int(wr[te].sum())}')
    res['selected'] = dict(mu=sel[0], k=sel[1], test_delta=dd, test_ci=ci, moved=int(mv[te].sum()), right=int(rt[te].sum()), wrong=int(wr[te].sum()))
    res['grid_class2like'] = {f'mu {mu} | K {k}': dict(delta=float(grid[(mu, k)][0][c2].mean()), moved=int(grid[(mu, k)][1][c2].sum()),
                                                     right=int(grid[(mu, k)][2][c2].sum()), wrong=int(grid[(mu, k)][3][c2].sum())) for (mu, k) in grid}
    for label, cfgs in (('probe rule (mu 0.5, K 5)', (0.5, 5)), ('selected rule', sel)):
        d, mv, rt, wr = grid[cfgs]
        print(f'{label} by stratum:')
        res[label] = {}
        for name, m in strata.items():
            if m.sum() < 50:
                continue
            dd, ci = RF.paired_ci(d[m])
            res[label][name] = dict(n=int(m.sum()), base=float(base[m].mean()), base_top1=float((base[m] == 1).mean()), delta=dd, ci95=ci,
                                    moved=int(mv[m].sum()), right=int(rt[m].sum()), wrong=int(wr[m].sum()))
            print(f"  {name:40s} n={int(m.sum()):6d} | HR alone {base[m].mean():.3f}/{(base[m] == 1).mean():.2f} | delta {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] "
                  f"| moved {int(mv[m].sum()):5d} right {int(rt[m].sum()):5d} wrong {int(wr[m].sum()):5d}")
    # the same rule without the reference exclusion, for the record
    d, mv, rt, wr = rule(0.5, 5, no_flag=False)
    dd, ci = RF.paired_ci(d[c2])
    print(f'probe rule WITHOUT the reference exclusion, class-2-like: {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] moved {int(mv[c2].sum())} right {int(rt[c2].sum())} wrong {int(wr[c2].sum())}')
    res['probe_rule_no_exclusion_class2like'] = dict(delta=dd, ci95=ci, moved=int(mv[c2].sum()), right=int(rt[c2].sum()), wrong=int(wr[c2].sum()))
    (OUT / 'p21_eval.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

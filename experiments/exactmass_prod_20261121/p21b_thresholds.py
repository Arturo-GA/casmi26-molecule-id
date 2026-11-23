"""P21b (exploratory): where is a documentation-driven leader change precise?

Large unseen bench of P21 (base order = HR ranking). Challenger = the best documented candidate without the public
spectral-library flag among the first K of the base order (excluding the leader). For every query: challenger pop,
leader pop, challenger base rank; outcome right (challenger is the answer), wrong (leader is the answer) or neutral.
Tables of right/wrong by challenger pop and by the documentation gap, on the class-2-like natural products (the stratum
closest to the test) and on all class-2-like queries. Then threshold rules "challenger pop >= P and gap >= D",
selected on one half and reported on the other.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p21b_thresholds.py
Output: results/p21b_thresholds.json, results/p21b_cases.parquet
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

K = 5


def main():
    pairs = pd.read_parquet(OUT / 'p21_pairs.parquet')
    q = pd.read_parquet(OUT / 'p21_queries.parquet').set_index('q')
    pool = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'np_coconut', 'np_lotus', 'src_spectral_library']).groupby('inchikey14').max()
    pairs['pop'] = pool['pop'].reindex(pairs.key.values).values
    pairs['known'] = pairs['pop'].notna().values
    pairs['flag'] = pool.src_spectral_library.reindex(pairs.key.values).fillna(0).values > 0
    pairs['pop'] = pairs['pop'].fillna(0.0)
    isnp = ((pool.np_coconut > 0) | (pool.np_lotus > 0))
    pairs['np'] = isnp.reindex(pairs.key.values).fillna(False).values.astype(bool)
    pairs = pairs.sort_values(['q', 'hr'], ascending=[True, False], kind='stable').reset_index(drop=True)
    bounds = np.r_[0, np.flatnonzero(np.diff(pairs.q.values)) + 1, len(pairs)]
    P, KN, FL, TR, NP_, HRs = pairs['pop'].values, pairs.known.values, pairs.flag.values, pairs.is_true.values, pairs['np'].values, pairs.hr.values
    rec = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        ti = int(np.flatnonzero(TR[a:b])[0])
        n = min(b - a, K)
        pop, known, flag = P[a:a + n], KN[a:a + n], FL[a:a + n]
        hz = HRs[a:b]
        sd = hz.std() if hz.std() > 1e-9 else 1.0
        cand = np.flatnonzero(known[1:] & ~flag[1:]) + 1
        if not known[0] or len(cand) == 0:
            rec.append((pairs.q.values[a], ti, P[a + ti], KN[a + ti], FL[a + ti], NP_[a + ti], b - a, -1, np.nan, P[a], np.nan, FL[a], False, False))
            continue
        c = int(cand[np.argmax(pop[cand])])
        rec.append((pairs.q.values[a], ti, P[a + ti], KN[a + ti], FL[a + ti], NP_[a + ti], b - a, c + 1, pop[c], pop[0], (hz[0] - hz[c]) / sd, flag[0], ti == c, ti == 0))
    C = pd.DataFrame(rec, columns=['q', 'ti', 't_pop', 't_known', 't_flag', 't_np', 'n_cand', 'c_rank', 'c_pop', 'l_pop', 'z_gap', 'l_flag', 'right', 'wrong'])
    C['key'] = q.key.reindex(C.q.values).values
    C['half'] = [int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 for k in C.key]
    C['gap'] = C.c_pop - C.l_pop
    C['base_rr'] = np.where(C.ti < 25, 1.0 / (C.ti + 1), 0.0)
    C.to_parquet(OUT / 'p21b_cases.parquet', index=False)
    c2 = (~C.t_flag & C.t_known).values
    sets = {'class-2-like natural products': c2 & C.t_np.values, 'all class-2-like': c2}
    res = {}
    for sname, m in sets.items():
        S = C[m & (C.c_rank > 0)]
        print(f'== {sname}: n={int(m.sum())}, with an eligible challenger {len(S)}')
        print('   right / wrong by the challenger documentation (rows) and by its gap over the leader (columns)')
        cb = [(0, 3), (3, 5), (5, 8), (8, 12), (12, 99)]
        gb = [(-99, 0), (0, 2), (2, 4), (4, 6), (6, 99)]
        print('   challenger pop     ' + ''.join(f'gap {a if a > -99 else "<"}..{b if b < 99 else ">"}'.rjust(16) for a, b in gb))
        tab = {}
        for a, b in cb:
            cells = []
            for g1, g2 in gb:
                x = S[(S.c_pop >= a) & (S.c_pop < b) & (S.gap > g1) & (S.gap <= g2)]
                cells.append(f'{int(x.right.sum())}/{int(x.wrong.sum())}'.rjust(16))
                tab[f'pop {a}-{b} | gap {g1}..{g2}'] = [int(x.right.sum()), int(x.wrong.sum()), int(len(x))]
            print(f'   {str(a) + "-" + str(b):18s} ' + ''.join(cells))
        res[sname] = dict(n=int(m.sum()), table=tab)

    def gain(S, pmin, dmin, kmax=K, zmax=None):
        """delta of reciprocal rank when the challenger is promoted under the thresholds (old leader goes to rank 2)."""
        fire = (S.c_rank > 0) & (S.c_pop >= pmin) & (S.gap >= dmin) & (S.c_rank <= kmax)
        if zmax is not None:
            fire &= S.z_gap <= zmax
        ti, cr = S.ti.values, S.c_rank.values - 1
        new = np.where(ti == cr, 1.0, np.where(ti == 0, 0.5, np.where(ti > cr, 1.0 / (ti + 1), 1.0 / (ti + 2))))
        new = np.where(ti + 2 > 25, np.where(ti == cr, 1.0, 0.0), new) if False else new
        d = np.where(fire, new - S.base_rr.values, 0.0)
        return d, fire

    grid = [(p, dm, k) for p in (3, 4, 5, 6, 8, 10) for dm in (0, 1, 2, 3, 4, 6) for k in (2, 3, 5)]
    for sname, m in sets.items():
        S = C[m]
        A, B = S[S.half == 0], S[S.half == 1]
        best = max(grid, key=lambda g: gain(A, *g)[0].mean())
        d, fire = gain(B, *best)
        dd, ci = RF.paired_ci(d)
        rt, wr = int((fire & B.right).sum()), int((fire & B.wrong).sum())
        print(f'{sname}: thresholds selected on half 0 -> challenger pop >= {best[0]}, gap >= {best[1]}, first {best[2]} | half 1 (n={len(B)}): '
              f'{dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] moved {int(fire.sum())} right {rt} wrong {wr}')
        res[sname]['selected'] = dict(pop_min=best[0], gap_min=best[1], k=best[2], test_delta=dd, test_ci=ci, moved=int(fire.sum()), right=rt, wrong=wr)
        for label, g in (('pop >= 5, gap >= 2, first 5', (5, 2, 5)), ('pop >= 5, gap >= 4, first 5', (5, 4, 5)), ('pop >= 8, gap >= 4, first 5', (8, 4, 5)),
                         ('pop >= 4, gap >= 3, first 3', (4, 3, 3))):
            d, fire = gain(S, *g)
            dd, ci = RF.paired_ci(d)
            res[sname][label] = dict(delta=dd, ci95=ci, moved=int(fire.sum()), right=int((fire & S.right).sum()), wrong=int((fire & S.wrong).sum()))
            print(f'   fixed rule {label:30s}: {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] moved {int(fire.sum())} right {int((fire & S.right).sum())} wrong {int((fire & S.wrong).sum())}')
    (OUT / 'p21b_thresholds.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

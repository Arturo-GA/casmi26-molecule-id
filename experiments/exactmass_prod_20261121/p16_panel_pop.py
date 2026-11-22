"""P16: how much is the documentation prior worth when the scorer has not seen the molecule?  (protocol addendum P16)
Panel B2 candidates with the published fold-safe and A+B scores and the HR validation model; pop from the public
pool_popularity.csv (pop = log1p(substances) + log1p(pubmed)), joined on the 14-character key.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p16_panel_pop.py HR_NAME
Output: results/p16_panel_pop.json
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

MUS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]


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
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full', 'ab_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)[['fold0_full', 'ab_full']].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'HR']], on=['molecule', 'scorer_key'], how='inner')
    pop = pd.read_csv(EXT / 'pubchem_popularity_prior' / 'pool_popularity.csv',
                      usecols=['inchikey14', 'pop', 'log1p_substances', 'log1p_pubmed', 'log1p_patents', 'np_coconut', 'np_lotus', 'src_natural_product'])
    pop = pop.groupby('inchikey14', as_index=False).max()
    e = e.merge(pop, left_on='scorer_key', right_on='inchikey14', how='left')
    e['has_pop'] = e['pop'].notna()
    e['pop'] = e['pop'].fillna(0.0)
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
    groups = [g for _, g in e.groupby('molecule', sort=True)]
    tr = e[e.is_true]
    print(f'panel molecules {len(groups)} | mean candidates {len(e) / len(groups):.1f} | candidates with a pop record {e.has_pop.mean():.3f} '
          f'| truths with a pop record {tr.has_pop.mean():.3f}')
    pct = []
    for g in groups:
        t = g['pop'].values[g.is_true.values][0]
        pct.append(((g['pop'].values < t).sum() + 0.5 * ((g['pop'].values == t).sum() - 1)) / max(len(g) - 1, 1))
    print(f'truth pop: median {tr["pop"].median():.2f} | rivals median {e[~e.is_true]["pop"].median():.2f} | truth percentile within its list: median {np.median(pct):.3f}, '
          f'top of its list {np.mean(np.array(pct) >= 0.999):.3f}')

    def rr(fn, keep_leader_of=None):
        out = []
        for g in groups:
            s = np.asarray(fn(g), float).copy()
            ti = int(np.flatnonzero(g.is_true.values)[0])
            t = s[ti]
            if keep_leader_of is not None:                   # the scorer's own leader stays first; the rest by s
                lead = int(np.argmax(np.asarray(keep_leader_of(g), float)))
                if lead == ti:
                    out.append(1.0)
                    continue
                m = np.ones(len(s), bool)
                m[lead] = False
                rank = 2 + (s[m] > t + 1e-12).sum() + ((np.abs(s[m] - t) <= 1e-12).sum() - 1) / 2
            else:
                rank = 1 + (s > t + 1e-12).sum() + ((np.abs(s - t) <= 1e-12).sum() - 1) / 2
            out.append(1 / rank if rank <= 25 else 0.0)
        return np.array(out)

    z = RF.zscore
    scorers = {'fold-safe FPNet': lambda g: z(g.fold0_full.values), 'A+B': lambda g: z(g.ab_full.values), 'HR': lambda g: z(g.HR.values),
               'A+B + HR': lambda g: z(g.ab_full.values) + z(g.HR.values)}
    res = {'n': len(groups)}
    a = rr(lambda g: g['pop'].values)
    res['pop alone'] = dict(mrr=float(a.mean()), top1=float((a == 1).mean()))
    print(f"pop alone: MRR {a.mean():.4f} top1 {(a == 1).mean():.3f}")
    for label, fn in scorers.items():
        base = rr(fn)
        free = {mu: rr(lambda g: fn(g) + mu * g['pop'].values / 20.0) for mu in MUS}
        kept = {mu: rr(lambda g: fn(g) + mu * g['pop'].values / 20.0, keep_leader_of=fn) for mu in MUS}

        def crossfit(table):
            cv = []
            for rep in range(20):
                perm = np.random.default_rng(100 + rep).permutation(len(groups))
                dl = np.zeros(len(groups))
                for f in range(5):
                    te = perm[f::5]
                    trn = np.setdiff1d(perm, te)
                    best = max(MUS, key=lambda m: table[m][trn].mean())
                    dl[te] = table[best][te] - base[te]
                cv.append(dl)
            return np.mean(cv, axis=0)
        cf_free, cf_kept = crossfit(free), crossfit(kept)
        d_free, ci_free = RF.paired_ci(cf_free)
        d_kept, ci_kept = RF.paired_ci(cf_kept)
        d_gap, ci_gap = RF.paired_ci(cf_free - cf_kept)
        bm = max(MUS, key=lambda m: free[m].mean())
        bk = max(MUS, key=lambda m: kept[m].mean())
        res[label] = dict(base_mrr=float(base.mean()), base_top1=float((base == 1).mean()),
                          free=dict(best_mu=bm, mrr=float(free[bm].mean()), top1=float((free[bm] == 1).mean()), crossfit_delta=d_free, ci95=ci_free,
                                    by_mu={str(m): float(free[m].mean()) for m in MUS}),
                          leader_kept=dict(best_mu=bk, mrr=float(kept[bk].mean()), top1=float((kept[bk] == 1).mean()), crossfit_delta=d_kept, ci95=ci_kept),
                          free_minus_kept=dict(delta=d_gap, ci95=ci_gap))
        print(f"{label:16s} alone {base.mean():.4f}/{(base == 1).mean():.3f} | + pop, leader free: best mu {bm} -> {free[bm].mean():.4f}/{(free[bm] == 1).mean():.3f}, "
              f"crossfit {d_free:+.4f} [{ci_free[0]:+.4f},{ci_free[1]:+.4f}] | leader kept: best mu {bk} -> {kept[bk].mean():.4f}, crossfit {d_kept:+.4f} "
              f"[{ci_kept[0]:+.4f},{ci_kept[1]:+.4f}] | free - kept {d_gap:+.4f} [{ci_gap[0]:+.4f},{ci_gap[1]:+.4f}]")
    # strata (exploratory): class-2-like molecules (no reference spectrum in another library) and documentation level
    diff = pd.read_parquet(EXT / 'np_panel_benchmark' / 'panel_difficulty.parquet', columns=['molecule', 'reference_spectrum_elsewhere']).set_index('molecule')
    mols = [g.molecule.iloc[0] for g in groups]
    has_ref = diff.reference_spectrum_elsewhere.reindex(mols).fillna(False).values.astype(bool)
    tpop = np.array([g['pop'].values[g.is_true.values][0] for g in groups])
    q1, q2 = np.quantile(tpop, [1 / 3, 2 / 3])
    strata = {'reference spectrum elsewhere (class-1-like)': has_ref, 'no reference spectrum elsewhere (class-2-like)': ~has_ref,
              f'answer pop <= {q1:.1f} (least documented third)': tpop <= q1, f'answer pop {q1:.1f}-{q2:.1f}': (tpop > q1) & (tpop <= q2),
              f'answer pop > {q2:.1f}': tpop > q2, 'answer pop < 8': tpop < 8, 'answer pop < 5': tpop < 5}
    fn = scorers['A+B + HR']
    base = rr(fn)
    res['strata (A+B + HR)'] = {}
    print('strata, scorer A+B + HR, fixed mu (no fitting): MRR alone -> with pop at mu 1 / 2 / 4 / 8 (leader free) | leader kept at mu 4')
    tab = {mu: rr(lambda g: fn(g) + mu * g['pop'].values / 20.0) for mu in (1.0, 2.0, 4.0, 8.0)}
    kept4 = rr(lambda g: fn(g) + 4.0 * g['pop'].values / 20.0, keep_leader_of=fn)
    for sname, m in strata.items():
        if m.sum() < 8:
            print(f'  {sname}: n={int(m.sum())} (too few)')
            continue
        d4, ci4 = RF.paired_ci(tab[4.0][m] - base[m])
        res['strata (A+B + HR)'][sname] = dict(n=int(m.sum()), base=float(base[m].mean()), base_top1=float((base[m] == 1).mean()),
                                              by_mu={str(mu): float(tab[mu][m].mean()) for mu in tab}, top1_mu4=float((tab[4.0][m] == 1).mean()),
                                              delta_mu4=d4, ci95_mu4=ci4, leader_kept_mu4=float(kept4[m].mean()))
        print(f"  {sname:48s} n={int(m.sum()):3d} | alone {base[m].mean():.3f}/{(base[m] == 1).mean():.2f} -> " +
              ' / '.join(f'{tab[mu][m].mean():.3f}' for mu in tab) + f" | top-1 at mu 4: {(tab[4.0][m] == 1).mean():.2f} | "
              f"delta mu 4 {d4:+.3f} [{ci4[0]:+.3f},{ci4[1]:+.3f}] | leader kept {kept4[m].mean():.3f}")
    (OUT / 'p16_panel_pop.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

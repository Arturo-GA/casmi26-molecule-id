import pandas as pd, numpy as np, json
p = pd.read_parquet(r'C:/Kaggle/CASMI 2026/research/external/np_panel_benchmark/panel_difficulty.parquet')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
p['grp'] = p.np_pathway.fillna('unclassified')
def rr(x):
    x = pd.to_numeric(x, errors='coerce')
    return np.where(x.isna() | (x > 25), 0.0, 1.0 / x)
f = lambda d: pd.Series(dict(
    n=len(d), sf_ids_med=d.same_formula_window_identities.median(),
    foldsafe_sf_top1=(pd.to_numeric(d.fold0_full_same_formula_rank_min, errors='coerce') == 1).mean(),
    foldsafe_sf_top25=(pd.to_numeric(d.fold0_full_same_formula_rank_min, errors='coerce') <= 25).mean(),
    foldsafe_sf_mrr=rr(d.fold0_full_same_formula_rank_min).mean(),
    seenAB_sf_top1=(pd.to_numeric(d.ab_full_same_formula_rank_min, errors='coerce') == 1).mean(),
    pop_sf_top1=(pd.to_numeric(d.popularity_same_formula_rank_min, errors='coerce') == 1).mean(),
    prior_v10_sf_top1=(pd.to_numeric(d.prior_v10_same_formula_rank_min, errors='coerce') == 1).mean(),
    foldsafe_window_mrr=rr(d.fold0_full_window_rank_min).mean()))
t = p.groupby('grp').apply(f)
t.loc['ALL'] = f(p)
print(t.sort_values('n', ascending=False).to_string(float_format=lambda x: f'{x:.3f}'))
sup = p.groupby(p.np_superclass.fillna('unclassified')).apply(f).sort_values('n', ascending=False).head(12)
print(sup.to_string(float_format=lambda x: f'{x:.3f}'))
# relation between documentation rank and fold-safe rank: when doc prior fails, does the unseen model rescue?
a = pd.to_numeric(p.popularity_same_formula_rank_min, errors='coerce'); b = pd.to_numeric(p.fold0_full_same_formula_rank_min, errors='coerce')
print('pop top1', (a==1).sum(), '| pop not top1', (a>1).sum(), '| of which foldsafe top1', ((a>1)&(b==1)).sum(), 'foldsafe<=5', ((a>1)&(b<=5)).sum(), '| pop>5', (a>5).sum())
print('n spectra per molecule quantiles', p.n_query_spectra.quantile([.25,.5,.75]).to_dict())

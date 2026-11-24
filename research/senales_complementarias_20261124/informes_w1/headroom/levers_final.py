import numpy as np, pandas as pd, json
from pathlib import Path
OUT = Path(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom')
M = pd.read_parquet(OUT / 'mols_enriched.parquet')
RNG = np.random.default_rng(11)
def lev(d):
    rk = d['rank'].values; n = len(d); a = np.isnan(rk)
    cost = sum((1/x - 1/(x+1)) if x < 25 else 1/25 for x in rk if not np.isnan(x) and x >= 2) / n
    return dict(n=n, MRR=d.rr.mean(), top1=d.top1.mean(), tail=d['tl'].mean(), absent=a.mean(),
                L1_leader=np.nansum([1-1/x for x in rk if not np.isnan(x)])/n,
                L2_ge3_to2=np.nansum([0.5-1/x for x in rk if not np.isnan(x) and x >= 3])/n,
                L2_3to5_to2=np.nansum([0.5-1/x for x in rk if not np.isnan(x) and 3 <= x <= 5])/n,
                L3_formula=(d.rr_formula_oracle - d.rr).mean(),
                L4_ins2_max=0.5*a.mean(), shift_cost=cost, be_p=2*cost, be_h=(cost/(0.5*a.mean())) if a.any() else np.nan,
                L5_retrieve=((d.absent & d.in_tier).sum() * d.loc[d.present, 'rr'].mean())/n)
S = {'all': M, '(c) not in extlib': M[M.ext3.str.startswith('c')], '(c) & NP pool': M[M.ext3.str.startswith('c') & (M.np_status == 'natural_product')],
     '(c) & no NP annot.': M[M.ext3.str.startswith('c') & (M.np_status != 'natural_product')], 'weak group': M[M.weak], 'neg only': M[M.pol == 'neg only']}
t = pd.DataFrame({k: lev(v) for k, v in S.items()}).T
pd.set_option('display.width', 250)
print(t.to_string(float_format=lambda x: f'{x:.3f}'))
f = (0.490 - 0.456) / M.loc[M['tl'], 'rr'].mean() / M['tl'].mean()
print('LB tail scale factor', round(f, 3))
al = t.loc['all']
print('LB-scaled: L1', round(al.L1_leader*f, 3), 'L2>=3', round(al.L2_ge3_to2*f, 3), 'L2 3-5', round(al.L2_3to5_to2*f, 3), 'L3', round(al.L3_formula*f, 3), 'shift cost', round(al.shift_cost*f, 4),
      'be_p', round(2*al.shift_cost*f, 4), 'be_h(absent 0.423)', round(al.shift_cost*f/(0.5*0.4232), 4), 'ins2 max', round(0.5*0.4232, 3))
# bootstrap CI for (c) MRR and absent
for k in ['(c) not in extlib', '(c) & NP pool', 'neg only']:
    d = S[k]; x = d.rr.values; b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    print(k, 'MRR CI', np.quantile(b, [0.025, 0.975]).round(3))
t.to_csv(OUT / 'levers_final.csv')

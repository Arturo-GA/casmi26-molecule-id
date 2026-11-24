import json, numpy as np, pandas as pd
from pathlib import Path
OUT = Path(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom')
O = Path(r'C:/Kaggle/CASMI 2026/experiments/r10b_external_np_0501/outputs/raw0501_runpod_l40s_fp16_empty_pool_v2')
M = pd.read_parquet(OUT / 'mols_enriched.parquet'); C = pd.read_parquet(OUT / 'cands.parquet'); N = len(M)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
ev = pd.read_parquet(O / 'final_candidate_evidence.parquet')
pool = pd.read_csv(r'C:/Kaggle/CASMI 2026/research/external/pubchem_popularity_prior/pool_popularity.csv', usecols=['inchikey14'])
pk = set(pool.inchikey14)
C = C.merge(ev[['molecule_id', 'smiles', 'main_rank', 'pubchem_rank', 'baseline_rank']], on=['molecule_id', 'smiles'], how='left')
C['in_pool'] = C.plain_key.isin(pk) | C.metric_key.isin(pk)
C['src'] = np.where(C.main_rank.fillna(0) > 0, 'main list', np.where(C.pubchem_rank.fillna(0) > 0, 'PubChem channel only', 'other/generated'))
tr = C[C.is_truth]
print('truth candidates (present answers)', len(tr))
print(pd.crosstab(tr.src, tr.pos == 1, margins=True))
print('truth in pool share:', tr.in_pool.mean(), '| leaders in pool share:', C[C.pos == 1].in_pool.mean(), '| all candidates in pool share:', C.in_pool.mean())
print('pool share by rank bucket:', C.groupby(pd.cut(C.pos, [0, 1, 5, 10, 25])).in_pool.mean().round(3).to_dict())
print('src share by rank bucket:\n', pd.crosstab(pd.cut(C.pos, [0, 1, 5, 10, 25]), C.src, normalize='index').round(3))
# clean (c) subset levers
c = M[M.ext3.str.startswith('c')]
for nm, d in [('(c) not in extlib, all', c), ('(c) NP pool', c[c.np_status == 'natural_product']), ('(c) no NP annotation', c[c.np_status != 'natural_product'])]:
    rk = d['rank'].values; n = len(d)
    tl = d[d['tl']]
    cost = sum((1 / x - 1 / (x + 1)) if x < 25 else 1 / 25 for x in rk if not np.isnan(x) and x >= 2) / n
    print(f"{nm}: n {n} MRR {d.rr.mean():.3f} top1 {d.top1.mean():.3f} tail {d['tl'].mean():.3f} absent {d.absent.mean():.3f} | tail same-formula leader {tl.leader_formula_ok.mean():.2f} | "
          f"perfect leader +{np.nansum([(1-1/x) for x in rk if not np.isnan(x)])/n:.3f} | ranks>=3->2 +{np.nansum([(0.5-1/x) for x in rk if not np.isnan(x) and x>=3])/n:.3f} | "
          f"formula oracle +{(d.rr_formula_oracle-d.rr).mean():.3f} | insert@2 max +{0.5*np.isnan(rk).mean():.3f} shift cost/list {cost:.4f} breakeven p {2*cost:.3f} | absent in tier {int((d.absent & d.in_tier).sum())}/{int(d.absent.sum())}")
A = M[M.absent]
print('absent: in LOTUS table', int(A.in_lotus_table.sum()), '| absent in neither tier nor pool', int((~A.in_tier & ~A.in_pool).sum()), '| in neither, by ext3', A[~A.in_tier & ~A.in_pool].ext3.value_counts().to_dict())
print('absent (c): cat', A[A.ext3.str.startswith('c')].cat.value_counts().to_dict(), '| lfo', A[A.ext3.str.startswith('c')].leader_formula_ok.mean().round(3), '| class', A[A.ext3.str.startswith('c')].chem_class.value_counts().to_dict())
print('absent (c): usi_lib top', A[A.ext3.str.startswith('c')].usi_lib.value_counts().head(6).to_dict())
print('absent (c): drug_db share', A[A.ext3.str.startswith('c')].drug_db.mean().round(3), 'vs all (c)', M[M.ext3.str.startswith('c')].drug_db.mean().round(3))
# negative-only lists
neg = M[M.pol == 'neg only']
print('neg only: n', len(neg), 'np pool share', (neg.np_status=='natural_product').mean().round(3), 'lfo', neg.leader_formula_ok.mean().round(3), 'ext3', neg.ext3.value_counts().to_dict(), 'formula oracle +', round((neg.rr_formula_oracle-neg.rr).mean(),3))

import numpy as np, pandas as pd
from pathlib import Path
OUT = Path(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom')
M = pd.read_parquet(OUT / 'mols_enriched.parquet')
hl = M[M.library_max >= 0.825]
print('libmax>=0.825: n', len(hl), 'absent', int(hl.absent.sum()), '| ext3', hl.ext3.str[0].value_counts().to_dict(), '| tan(leader,truth) median', round(hl.tan_leader.median(),3),
      '| absent max_tan_nontruth', hl[hl.absent].max_tan_nontruth.round(2).tolist(), '| leader fdelta (absent)', hl[hl.absent].leader_fdelta.tolist())
for nm, d in [('weak (c)', M[M.weak & M.ext3.str.startswith('c')]), ('tier (c)', M[~M.weak & M.ext3.str.startswith('c')])]:
    print(nm, 'n', len(d), 'MRR', round(d.rr.mean(),3), 'top1', round(d.top1.mean(),3), 'tail', round(d['tl'].mean(),3), 'absent', round(d.absent.mean(),3), 'NP pool', int((d.np_status=='natural_product').sum()))
# absent: tanimoto of truth to leader when leader formula right; and to best analog
a = M[M.absent]
print('absent with same-formula leader: n', int(a.leader_formula_ok.sum()), 'tan_leader median', round(a[a.leader_formula_ok].tan_leader.median(),3))
# documentation rank of truth vs list: fraction of absent truths with tier_pop above the median of their list
C = pd.read_parquet(OUT / 'cands.parquet')
T = pd.read_parquet(OUT / 'tier_info.parquet').set_index('key')
C['tp'] = [T.tier_pop.get(p, T.tier_pop.get(m, np.nan)) if isinstance(p, str) else np.nan for p, m in zip(C.plain_key, C.metric_key)]
med = C.groupby('molecule_id').tp.median()
a2 = a.assign(list_med=a.molecule_id.map(med))
print('absent truth doc > list median doc:', int((a2.tier_pop > a2.list_med).sum()), 'of', int(a2.tier_pop.notna().sum()))
t1 = M[M.top1].assign(list_med=lambda d: d.molecule_id.map(med))
print('top1 truth doc > list median doc:', int((t1.tier_pop > t1.list_med).sum()), 'of', int(t1.tier_pop.notna().sum()))

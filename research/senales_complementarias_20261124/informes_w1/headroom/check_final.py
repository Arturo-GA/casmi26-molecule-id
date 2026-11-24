import pandas as pd, numpy as np
M = pd.read_parquet(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom/mols_enriched.parquet')
ms = M.usi_lib.str.contains('MULTIPLEX')
for k in ['a', 'b', 'c']:
    d = M[M.ext3.str[0] == k]; print(k, len(d), 'multiplex', int(ms[d.index].sum()))
print('multiplex total', int(ms.sum()), 'of', len(M))
print('NP pool np_score median', round(M[M.np_status=='natural_product'].np_score.median(), 2), '| all', round(M.np_score.median(), 2))
print('REFRAME share in (c):', round(M[M.ext3.str[0]=='c'].usi_lib.str.contains('REFRAME').mean(), 3))
d = M[M.popb.isin(['5-8','>=8'])]; print('doc>=5', len(d), round(d.rr.mean(),3), round(d.top1.mean(),3), round(d['tl'].mean(),3), round(d.absent.mean(),3))

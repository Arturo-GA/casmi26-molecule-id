import pandas as pd
M = pd.read_parquet(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom/mols_enriched.parquet')
def fam(s):
    return 'MULTIPLEX' if 'MULTIPLEX' in s else 'REFRAME' if 'REFRAME' in s else 'other'
M['fam'] = M.usi_lib.map(fam)
print(pd.crosstab(M.fam, M.np_status, margins=True))
print(pd.crosstab(M.fam, M.cohort, margins=True))
print(M[M.fam == 'other'].usi_lib.value_counts().head(10).to_dict())
g = M.groupby('fam').agg(n=('rr','size'), MRR=('rr','mean'), top1=('top1','mean'), absent=('absent','mean'))
print(g.round(3))

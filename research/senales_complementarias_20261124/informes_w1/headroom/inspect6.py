import pyarrow.parquet as pq, pandas as pd, numpy as np
pf = pq.ParquetFile(r'C:/Kaggle/CASMI 2026/data/train.parquet')
print(pf.schema_arrow)
print(pf.metadata.num_rows, pf.metadata.num_row_groups)
mc = pq.read_schema(r'C:/Kaggle/CASMI 2026/research/external/np_panel_benchmark/main_candidates.parquet'); print(mc)
pt = pd.read_parquet(r'C:/Kaggle/CASMI 2026/research/external/np_panel_benchmark/panel_truth_formula.parquet'); print(pt.shape, pt.columns.tolist()); print(pt.head(3).to_string())
M = pd.read_parquet(r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom/mols_enriched.parquet')
print('in_lotus_table', M.in_lotus_table.sum(), 'tier src&4', ((M.tier_src & 4) > 0).sum(), 'tier src&1', ((M.tier_src & 1) > 0).sum(), 'tier src&32', ((M.tier_src & 32) > 0).sum(), 'in_tier', M.in_tier.sum())
print(M.groupby('np_status')[['in_lotus_table','pool_lotus','pool_coconut']].sum())

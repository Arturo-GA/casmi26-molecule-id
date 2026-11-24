import pandas as pd, numpy as np
p = pd.read_parquet(r'C:/Kaggle/CASMI 2026/research/external/np_panel_benchmark/panel_difficulty.parquet')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80)
print(p.iloc[:3].T.to_string())
print(p.describe().T[['count','mean','50%']].to_string())

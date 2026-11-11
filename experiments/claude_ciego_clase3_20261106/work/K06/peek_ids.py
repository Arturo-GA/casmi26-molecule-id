import sys, json
import numpy as np, pandas as pd
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
print(ids.columns.tolist(), len(ids))
print(ids.head(3).to_string())
man = json.loads(open(T + "/manifest.json").read())
print({k: (v if not isinstance(v, dict) else list(v.items())[:20]) for k, v in man.items()})

import json, numpy as np, pandas as pd
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
print({k:(v if not isinstance(v,(list,dict)) or len(v)<40 else str(type(v))+str(len(v))) for k,v in man.items()})
ids = pd.read_parquet(d/"identities.parquet")
print(ids.shape, ids.columns.tolist())
print(ids.head(3).to_string())
for n in ('prec','mode','adduct','lib','ident','mz','w'):
    a = np.load(d/f"{n}.npy", mmap_mode="r"); print(n, a.shape, a.dtype)

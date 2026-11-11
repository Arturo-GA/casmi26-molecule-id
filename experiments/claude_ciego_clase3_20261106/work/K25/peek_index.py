import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
print({k: (v if not isinstance(v, dict) or len(v) < 30 else f'dict[{len(v)}]') for k, v in man.items()})
ids = pd.read_parquet(d/'identities.parquet')
print(ids.columns.tolist(), len(ids))
print(ids.head())
for n in ('prec','mode','adduct','lib','ident','mz','w'):
    a = np.load(d/f'{n}.npy', mmap_mode='r')
    print(n, a.shape, a.dtype)

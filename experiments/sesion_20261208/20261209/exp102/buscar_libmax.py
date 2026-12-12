"""EXP102: is lib_max stored anywhere in A's replay? P53 needs it per molecule."""
import glob
import os
import sys

import pandas as pd

W = r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100\out\w_base'
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

for p in sorted(glob.glob(os.path.join(W, '*.parquet'))):
    try:
        cols = list(pd.read_parquet(p, columns=None).columns) if os.path.getsize(p) < 8e7 \
            else list(pd.read_parquet(p).columns)
    except Exception as e:
        print(os.path.basename(p), 'no se pudo leer:', str(e)[:60])
        continue
    hit = [c for c in cols if 'lib' in c.lower() or 'max' in c.lower()]
    print(f'{os.path.basename(p):42s} {len(cols):3d} columnas'
          + (f' | candidatas: {hit}' if hit else ''))

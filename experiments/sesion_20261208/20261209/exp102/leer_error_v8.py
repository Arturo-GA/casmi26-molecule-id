"""EXP102: pull the actual error out of the v8 kernel log, after the RDKit wheel fix worked."""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
t = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\neg_v8'
         r'\casmi26-neg-blind-measure.log').read_text(encoding='utf-8')
for linea in json.loads(t):
    d = linea.get('data', '')
    if 'meta: {' in d:
        s = d.split('meta: ', 1)[1]
        try:
            meta = json.loads(s)
        except Exception:
            print(s[-2000:])
            continue
        print(f"=== {d.split(' meta')[0]} === status {meta.get('status')} | "
              f"n_scored {meta.get('n_scored')}")
        for e in meta.get('errors', [])[:1]:
            print(e[-1600:])
        print()

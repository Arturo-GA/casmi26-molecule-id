"""EXP102: which replay file scores 0.655002 on the 607? That identifies Codex's "A" exactly.

Our w_base/submission.csv scores 0.644917, so one of the other saved replays is his baseline. Instead
of asking, measure every 607-row replay on this machine and look for the match.
"""
import glob
import json
import os
import sys

import pandas as pd

R = r'C:\Users\MSI\Documents\KAGGLE\CASMI'
sys.path.insert(0, R + r'\exp101')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import p7  # noqa: E402

TARGET_607 = 0.655002
TARGET_CLEAN = 0.455403

lab = json.loads(open(R + r'\exp100\pod2\labels607.json', encoding='utf-8').read())
rows = []
for p in sorted(glob.glob(R + r'\exp100\out\**\submission*.csv', recursive=True)):
    try:
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception:
        continue
    if len(d) != 607:
        continue
    L = {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}
    tot = cl = 0.
    n_t = n_c = 0
    for m, v in lab.items():
        if m not in L:
            continue
        k = L[m]
        rr = 1. / (k.index(v[0]) + 1) if v[0] in k else 0.
        tot += rr
        n_t += 1
        if v[1] != 'np250':
            cl += rr
            n_c += 1
    a, b = tot / n_t, cl / n_c
    rows.append((abs(a - TARGET_607), a, b, os.path.relpath(p, R)))

rows.sort()
print(f'buscando 607 = {TARGET_607} y limpias = {TARGET_CLEAN}\n')
print(f'{"MRR 607":>10s} {"MRR limpias":>12s}  archivo')
for diff, a, b, rel in rows[:12]:
    mark = '  <== COINCIDE' if diff < 5e-5 else ''
    print(f'{a:10.6f} {b:12.6f}  {rel}{mark}')
print(f'\ntotal de replays de 607 medidos: {len(rows)}')

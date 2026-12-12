"""EXP102: what APRIOR actually is, and what a candidate with no record receives.

Reads the 0.532 notebook's cells as text. No execution.
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # the cells carry non-cp1252 characters

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\ext_cosmorin532'
          r'\casmi26-0532-repro-iter17-keep1\casmi26-0532-repro-iter17-keep1.ipynb')

nb = json.loads(NB.read_text(encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells']]
print(f'{NB.name}: {len(cells)} cells\n')

# the override that decides everything: line 142 of cell 2 sets ENABLE_APRIOR again
c2 = cells[2].splitlines()
print('=== cell 2, lines 134-147 (context of the override) ===')
for j in range(134, min(148, len(c2))):
    print(f'  {j:4d}| {c2[j]}')
print()

for i, src in enumerate(cells):
    if 'APRIOR' not in src:
        continue
    print(f'=== cell {i} ({len(src)} chars) ===')
    for j, l in enumerate(src.splitlines()):
        if re.search(r'APRIOR|nanmin|nanmean|np\.nan|fillna|_AP_|pop|POP', l):
            print(f'  {j:4d}| {l.strip()[:150]}')
    print()

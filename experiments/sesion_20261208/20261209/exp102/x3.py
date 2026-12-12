"""EXP102 X-3: which file feeds the ExtLib overlay of the 0.532 pipeline, and does its NIST filter bite?

The stage is guarded by EXTLIB_NIST_CLEAN = True, commented as a host-rule compliance filter that drops
NIST-derived rows. This finds the cell that reads the library, prints the filter's own code, and then
looks at the dataset on disk to count the NIST-derived rows and whether the filter's column exists -
a filter keyed on a column that is absent would silently pass everything.
"""
import json
import re
from pathlib import Path

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp98\kernels\arm1\casmi26-0532-iter17-frnet-exp19tail.ipynb')
nb = json.loads(NB.read_text(encoding='utf-8'))
PAT = re.compile(r'EXTLIB|source_library|read_parquet|read_csv|/kaggle/input|NIST', re.I)

for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', ''))
    if 'EXTLIB_NIST_CLEAN' not in src and 'source_library' not in src:
        continue
    print(f'=== cell {i} ({len(src)} chars)')
    for ln in src.splitlines():
        if PAT.search(ln):
            print('   ', ln.strip()[:200])

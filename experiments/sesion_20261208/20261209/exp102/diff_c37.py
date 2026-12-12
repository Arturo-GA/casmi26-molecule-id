"""EXP102: the one-character difference in cell 37, and what C's new cell 43 actually reads."""
import difflib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
REF = R / 'exp98/kernels/arm1/casmi26-0532-iter17-frnet-exp19tail.ipynb'
C = R / 'investigacion/codex/laboratorio/final_cartera_calibrada.ipynb'


def cells(p):
    nb = json.loads(p.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c.get('cell_type') == 'code']


ref, c = cells(REF), cells(C)
print('=== diferencia en la celda 37 ===')
for line in difflib.unified_diff(ref[37].splitlines(), c[37].splitlines(),
                                 'arm1/37', 'C/37', lineterm='', n=1):
    print(' ', line[:160])

print('\n=== celda 43 de C: rutas y entradas que usa ===')
for l in c[43].splitlines():
    if re.search(r"Path\(|open\(|read_text|read_csv|read_parquet|/kaggle|os\.environ|glob", l):
        print('   ', l.strip()[:150])
print('\n=== celda 43: escribe donde ===')
for l in c[43].splitlines():
    if re.search(r"to_csv|write_text|writer|open\(.*'w'", l):
        print('   ', l.strip()[:150])

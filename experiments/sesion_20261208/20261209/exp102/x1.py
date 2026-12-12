"""EXP102 X-1: locate the external-library (extlib) stage in the sealed 0.532 pipeline and find out which
file it reads - because if that library carries GNPS-NIST14-MATCHES rows or the CASMI subset of MassBank,
heads that depend on them are a rules problem, not an improvement.

The notebook is one JSON line, so grep over the file only ever matches line 1. This walks the cells.
"""
import json
import re
import sys
from pathlib import Path

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp98\kernels\arm1\casmi26-0532-iter17-frnet-exp19tail.ipynb')
PAT = re.compile(r'extlib|apex|massbank|mass_bank|gnps|nist|external.?lib|TAU|_LIB_GUARD|library_max', re.I)


def main():
    nb = json.loads(NB.read_text(encoding='utf-8'))
    cells = nb['cells']
    print(f'{len(cells)} cells\n')
    for i, c in enumerate(cells):
        src = ''.join(c.get('source', ''))
        hits = PAT.findall(src)
        if not hits:
            continue
        from collections import Counter
        cnt = Counter(h.lower() for h in hits)
        print(f'--- cell {i} ({c["cell_type"]}, {len(src)} chars) {dict(cnt)}')
        for ln in src.splitlines():
            if PAT.search(ln):
                print('   ', ln.strip()[:190])


if __name__ == '__main__':
    sys.exit(main())

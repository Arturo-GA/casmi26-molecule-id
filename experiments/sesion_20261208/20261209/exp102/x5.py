"""EXP102 X-5: print cell 13's validation assertions, to reuse them verbatim in the B' wrapper."""
import json
from pathlib import Path

NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\exp98\kernels\arm1\casmi26-0532-iter17-frnet-exp19tail.ipynb')
nb = json.loads(NB.read_text(encoding='utf-8'))
for i in (13, 26):
    src = ''.join(nb['cells'][i].get('source', ''))
    print(f'===== cell {i} ({len(src)} chars)')
    print(src[:4000])

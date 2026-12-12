"""EXP102: which notebook produced exp100/out/w_base/submission.csv?

The replay left a receipt: execution_receipt.json carries source_sha256 = fb08e3ab... This tries the
obvious hashings of every candidate notebook until one matches, which settles whether our w_base
replay or submission_arm1.csv corresponds to the notebook submitted as 59637501.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
TARGET = 'fb08e3ab3f8070202a78101d7cf3ff20df31f36e7d9b96188ef183b54397e86a'

CANDS = list(R.glob('exp98/kernels/*/*.ipynb')) + \
    list(R.glob('ext_cosmorin532/*/*.ipynb')) + \
    list(R.glob('exp101/kernels/*/*.ipynb')) + \
    list(R.glob('exp102/kernels/*/*.ipynb'))


def hashings(p):
    raw = p.read_bytes()
    nb = json.loads(raw.decode('utf-8'))
    code = [''.join(c['source']) for c in nb['cells'] if c.get('cell_type') == 'code']
    allc = [''.join(c['source']) for c in nb['cells']]
    yield 'archivo completo', hashlib.sha256(raw).hexdigest()
    yield 'celdas de codigo unidas con \\n', hashlib.sha256('\n'.join(code).encode()).hexdigest()
    yield 'celdas de codigo concatenadas', hashlib.sha256(''.join(code).encode()).hexdigest()
    yield 'todas las celdas unidas con \\n', hashlib.sha256('\n'.join(allc).encode()).hexdigest()
    yield 'todas las celdas concatenadas', hashlib.sha256(''.join(allc).encode()).hexdigest()


print(f'buscando source_sha256 = {TARGET[:16]}...  entre {len(CANDS)} notebooks\n')
hit = False
for p in CANDS:
    try:
        for how, h in hashings(p):
            if h == TARGET:
                print(f'COINCIDE: {p.relative_to(R)}  ({how})')
                hit = True
    except Exception as e:
        print(f'  {p.name}: no se pudo leer ({str(e)[:40]})')
if not hit:
    print('ninguna de las formas de hashear coincide con el recibo.')
    print('Eso significa que el notebook que produjo w_base/submission.csv no esta aqui tal cual,')
    print('o que el recibo hashea otra cosa (por ejemplo la fuente ya desempaquetada).')

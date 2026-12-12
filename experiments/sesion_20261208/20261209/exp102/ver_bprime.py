"""EXP102: inspect Codex's B' notebook against arm1, the same way C was checked before pushing."""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
BP = R / 'exp102/kernels/bprime/casmi26-0529-bprime-codex.ipynb'
ARM1 = R / 'exp98/kernels/arm1/casmi26-0532-iter17-frnet-exp19tail.ipynb'


def code(p):
    nb = json.loads(p.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c.get('cell_type') == 'code']


if not BP.exists():
    raise SystemExit(f'no existe {BP}')
b, a = code(BP), code(ARM1)
print(f'B\': {len(b)} celdas de codigo | arm1: {len(a)} celdas')
same = sum(1 for i in range(min(len(a), len(b)))
           if hashlib.sha256(a[i].encode()).digest() == hashlib.sha256(b[i].encode()).digest())
print(f'identicas byte a byte en las primeras {min(len(a), len(b))}: {same}')
for i in range(min(len(a), len(b))):
    if a[i] != b[i]:
        print(f'\n--- celda {i} difiere ---')
        la, lb = a[i].splitlines(), b[i].splitlines()
        for j in range(max(len(la), len(lb))):
            x = la[j] if j < len(la) else '<ausente>'
            y = lb[j] if j < len(lb) else '<ausente>'
            if x != y:
                print(f'  arm1: {x[:150]}')
                print(f'  B\'  : {y[:150]}')
for i in range(len(a), len(b)):
    print(f'\n--- celda {i} es nueva en B\' ({len(b[i])} caracteres) ---')
    print('\n'.join(b[i].splitlines()[:14]))
print('\n--- guardas: busco asserts y raise en la ultima celda ---')
last = b[-1]
print(f'ultima celda: {len(last)} caracteres | asserts {last.count("assert")} | '
      f'raise desnudo {"si" if chr(10) + "raise" in last else "no"} | '
      f'try/except {"si" if "try:" in last else "no"}')
print('\n--- celdas empaquetadas (lzma/b85) ---')
for i, c in enumerate(b):
    if 'lzma' in c or 'b85decode' in c:
        print(f'  celda {i}: empaquetada; assert de integridad '
              f'{"si" if "sha256" in c else "no"}')

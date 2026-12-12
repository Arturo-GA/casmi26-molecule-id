"""EXP102: what exactly does B's cell 41 assert, and is it the sealed one?

The coordinator's note names asserts L6, L8, L13 and L14. Before writing a cell that claims to
satisfy them, read them. The cell is packed, so this unpacks it IN MEMORY and prints only the assert
lines - no third-party import, nothing executed from the payload.
"""
import base64
import json
import lzma
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
BP = R / 'exp102/kernels/bprime/casmi26-0529-bprime-codex.ipynb'
nb = json.loads(BP.read_text(encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c.get('cell_type') == 'code']

for i in (40, 41, 42):
    src = cells[i]
    print(f'\n===== celda {i}: {len(src)} caracteres | '
          f'empaquetada={"si" if "b85decode" in src or "lzma" in src else "no"} | '
          f'asserts visibles={src.count("assert")} =====')
    for ln in src.splitlines():
        if 'assert' in ln or re.match(r'\s*#\s*L\d', ln):
            print('  ', ln.strip()[:170])
    m = re.search(r'b85decode\(\s*[\'"]([A-Za-z0-9!#$%&()*+\-;<=>?@^_`{|}~]+)[\'"]', src, re.S)
    if m:
        try:
            inner = lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8', 'replace')
            print(f'  --- contenido desempaquetado: {len(inner)} caracteres; sus asserts ---')
            for ln in inner.splitlines():
                if 'assert' in ln:
                    print('    ', ln.strip()[:170])
        except Exception as e:
            print(f'  no se pudo desempaquetar: {str(e)[:80]}')

"""EXP102: hash-verify Codex's variant-C notebook against the arm1 reference (A), cell by cell.

Checks what has to hold before pushing a submission kernel:
  - every one of arm1's cells present byte-for-byte (FRNet and the exp19 tail included),
  - which cells are new or modified,
  - a final cell that cannot raise,
  - a time guard,
  - internet off and is_private true in whatever metadata exists.
"""
import hashlib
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


def h(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


ref, c = cells(REF), cells(C)
print(f'arm1 (A): {len(ref)} celdas de codigo | C: {len(c)} celdas de codigo')
rh = [h(x) for x in ref]
ch = [h(x) for x in c]
missing = [i for i, x in enumerate(rh) if x not in ch]
extra = [i for i, x in enumerate(ch) if x not in rh]
print(f'celdas de A ausentes o modificadas en C: {len(missing)} -> {missing}')
print(f'celdas de C que no estan en A:           {len(extra)} -> {extra}')
for i in missing:
    print(f'\n--- A celda {i} ({len(ref[i])} chars) no aparece igual en C. Primeras lineas:')
    for l in ref[i].splitlines()[:3]:
        print('    ', l[:110])
for i in extra:
    print(f'\n+++ C celda {i} ({len(c[i])} chars) es nueva o modificada. Primeras lineas:')
    for l in c[i].splitlines()[:3]:
        print('    ', l[:110])

last = c[-1] if c else ''
print('\n--- envoltorio de seguridad ---')
print(f'  ultima celda tiene try/except: {"try:" in last and "except" in last}')
print(f'  ultima celda puede lanzar (raise suelto): '
      f'{bool(re.search(r"^\\s*raise\\b", last, re.M))}')
guard = [i for i, x in enumerate(c) if re.search(r'SESSION_S|BUDGET|time\.time\(\)\s*-\s*T0', x)]
print(f'  celdas con guarda de tiempo: {guard[:8]}')
asserts = [i for i, x in enumerate(c) if re.search(r'^\s*assert\b', x, re.M)]
print(f'  celdas con assert: {asserts[:12]}')
print(f'  celda 41 existe: {len(c) > 41} | asserts en la 41: '
      f'{len(re.findall(chr(94) + chr(92) + "s*assert", c[41], re.M)) if len(c) > 41 else "-"}')

md = C.parent / 'kernel-metadata.json'
print(f'\nmetadatos junto al notebook: {md.exists()}')
if md.exists():
    m = json.loads(md.read_text(encoding='utf-8-sig'))
    print({k: m.get(k) for k in ('id', 'enable_gpu', 'enable_internet', 'is_private',
                                 'docker_image', 'machine_shape')})

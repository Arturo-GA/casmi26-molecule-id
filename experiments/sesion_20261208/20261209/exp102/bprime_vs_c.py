"""EXP102: is B' the same notebook as C? And is B's last cell safe to run on Kaggle?

B' and C are both 44 cells, both arm1 with STRAT_ON=False plus MASS-TOP8 plus a postprocessor. If
their cell 43 differs, that difference IS the difference between the two candidates. The second
question matters more: B's cell 43 calls itself a postprocessor "for one local replay", and a cell
that writes paths of this machine would produce nothing on Kaggle.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
BP = R / 'exp102/kernels/bprime/casmi26-0529-bprime-codex.ipynb'
C = R / 'exp102/kernels/cartera_c/casmi26-0532-cartera-c.ipynb'


def code(p):
    nb = json.loads(p.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c.get('cell_type') == 'code']


b, c = code(BP), code(C)
print(f"B': {len(b)} celdas | C: {len(c)} celdas")
for i in range(min(len(b), len(c))):
    h1 = hashlib.sha256(b[i].encode()).hexdigest()[:12]
    h2 = hashlib.sha256(c[i].encode()).hexdigest()[:12]
    if h1 != h2:
        print(f'  celda {i} difiere: B\' {h1} | C {h2} '
              f'({len(b[i])} vs {len(c[i])} caracteres)')

print("\n--- rutas y entradas que nombra la ultima celda de B' ---")
last = b[-1]
for pat in (r"/kaggle/\S*", r"[A-Za-z]:[\\/][^\s'\"]+", r"Path\([^)]*\)",
            r"aplicar\([^)]*\)", r"read_parquet\([^)]*\)", r"to_csv\([^)]*\)"):
    for m in sorted(set(re.findall(pat, last)))[:8]:
        print(f'  {m[:130]}')

print("\n--- lo mismo en la ultima celda de C, para comparar ---")
lc = c[-1]
for pat in (r"/kaggle/\S*", r"[A-Za-z]:[\\/][^\s'\"]+", r"aplicar\([^)]*\)"):
    for m in sorted(set(re.findall(pat, lc)))[:8]:
        print(f'  {m[:130]}')

print("\n--- como se invoca al final de cada una ---")
for nm, src in (("B'", last), ('C', lc)):
    tail = [l for l in src.splitlines() if l.strip() and not l.startswith((' ', '\t', '#'))][-6:]
    print(f'  {nm}:')
    for l in tail:
        print(f'    {l[:140]}')

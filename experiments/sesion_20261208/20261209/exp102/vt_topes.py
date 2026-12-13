"""EXP102: topes y presupuesto del generador de analogos / capa VT en el kernel de A, y cuanto
margen de tiempo queda contra las 9 h de Kaggle."""
import glob
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(__file__).resolve().parent.parent

nbs = glob.glob(str(R / 'exp98/kernels/arm1/*.ipynb'))
print('notebooks de arm1:', [Path(x).name for x in nbs])
nb = json.loads(Path(nbs[0]).read_text(encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
print(f'celdas de codigo: {len(cells)}\n')

PAT = re.compile(
    r'^\s*([A-Z][A-Z0-9_]*(?:MAX|CAP|LIMIT|SEED|SEEDS|TOPK|TOP_K|PROP|PROPOS|BUDGET|ANALOG|VT|COV|'
    r'N)[A-Z0-9_]*)\s*=\s*(.{0,70})', re.M)
vistos = {}
for i, s in enumerate(cells):
    for m in PAT.finditer(s):
        k, v = m.group(1), m.group(2).strip().rstrip(',')
        if k not in vistos:
            vistos[k] = (i, v)
print('--- constantes con pinta de tope o presupuesto ---')
for k, (i, v) in sorted(vistos.items()):
    print(f'  c{i:02d}  {k:28s} = {v[:66]}')

print('\n--- lineas que mencionan analogos o semillas ---')
for i, s in enumerate(cells):
    for ln in s.splitlines():
        t = ln.strip()
        if len(t) > 150 or t.startswith('#'):
            continue
        if re.search(r'\b(analog|seed|propos|n_cand|vt_)\w*\s*[=\[(]', t, re.I):
            print(f'  c{i:02d}: {t[:120]}')

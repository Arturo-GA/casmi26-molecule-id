"""Qué cambia exactamente el 0.480 respecto del 0.479: modulos y celdas, con diffs legibles.

Los notebooks pueblan MODULES['x.py'] = '''...''' dentro de una celda grande. Se extraen por
regex sobre el fuente de la celda, no ejecutando nada. Solo lectura.
usage: python -I diff_layers.py [nombre_modulo_para_diff_completo]
"""
import json, re, hashlib, difflib, sys
from pathlib import Path

A = Path(r'C:\Kaggle\CASMI 2026\research\review_20261101\alexchilton\casmi26-lb-0-479-midx-exact-dedup-fill.ipynb')
B = Path(r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bb6026ce-3bad-4533-b013-dad300af9a83\scratchpad\pub\a480\casmi26-lb-0-480-neural-ensemble.ipynb')
WANT = sys.argv[1] if len(sys.argv) > 1 else None

PAT = re.compile(r"MODULES\[(['\"])([^'\"]+)\1\]\s*=\s*(r?)(['\"]{3})(.*?)\4", re.S)


def load(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    code = [(i, ''.join(c['source'])) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    mods = {}
    for i, src in code:
        for m in PAT.finditer(src):
            mods[m.group(2)] = m.group(5)
    return code, mods


ca, ma = load(A)
cb, mb = load(B)
print('modulos 0.479:', len(ma), '| 0.480:', len(mb))
print('solo 0.479:', sorted(set(ma) - set(mb)))
print('solo 0.480:', sorted(set(mb) - set(ma)))
print()
print('%-28s %9s %9s  %s' % ('modulo', 'chars479', 'chars480', 'estado'))
for k in sorted(set(ma) | set(mb)):
    x, y = ma.get(k), mb.get(k)
    if x is None or y is None:
        print('%-28s %9s %9s  %s' % (k, len(x) if x else '-', len(y) if y else '-', 'SOLO EN UNO'))
    elif x == y:
        print('%-28s %9d %9d  %s' % (k, len(x), len(y), 'identico'))
    else:
        d = [l for l in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm='', n=0)
             if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
        print('%-28s %9d %9d  %s' % (k, len(x), len(y), f'DIFERENTE ({len(d)} lineas +/-)'))
print()
print('celdas de codigo: 0.479 indices', [i for i, _ in ca], '| 0.480 indices', [i for i, _ in cb])
sa = {i: s for i, s in ca}
sb = {i: s for i, s in cb}
print()
print('CELDAS NO IDENTICAS (emparejadas por orden)')
for (ia, xa), (ib, xb) in zip(ca, cb):
    tag = 'identica' if xa == xb else 'DIFERENTE'
    if xa != xb:
        d = [l for l in difflib.unified_diff(xa.splitlines(), xb.splitlines(), lineterm='', n=0)
             if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
        print(f'  0.479[{ia:2d}] vs 0.480[{ib:2d}]: {tag}, {len(d)} lineas +/-  ({len(xa)} vs {len(xb)} chars)')
    else:
        print(f'  0.479[{ia:2d}] vs 0.480[{ib:2d}]: identica ({len(xa)} chars)')
if WANT and WANT in ma and WANT in mb:
    print()
    print(f'===== DIFF COMPLETO DE {WANT} =====')
    for line in difflib.unified_diff(ma[WANT].splitlines(), mb[WANT].splitlines(),
                                     fromfile='0.479/' + WANT, tofile='0.480/' + WANT, lineterm='', n=3):
        print(line)

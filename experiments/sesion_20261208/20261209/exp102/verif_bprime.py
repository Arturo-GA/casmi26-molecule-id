"""EXP102: verify the built B' kernel against Codex's source - cell by cell, by hash.

A build script that silently misplaces a cell is worse than no build script, so this checks the
result instead of trusting it: every original cell must survive byte-for-byte, in order, with
exactly two new cells, one of them immediately before the assert cell.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).resolve().parent
SRC = HERE / 'kernels/bprime/casmi26-0529-bprime-codex.ipynb'
OUT = HERE / 'kernels/bprime_push/casmi26-0529-bprime.ipynb'


def cells(p):
    nb = json.loads(p.read_text(encoding='utf-8'))
    return [(c.get('cell_type'), ''.join(c['source'])) for c in nb['cells']]


a, b = cells(SRC), cells(OUT)
print(f'origen {len(a)} celdas | construido {len(b)} celdas | diferencia {len(b) - len(a)}')
ha = [hashlib.sha256(s.encode()).hexdigest() for _, s in a]
hb = [hashlib.sha256(s.encode()).hexdigest() for _, s in b]
nuevas = [i for i, h in enumerate(hb) if h not in ha]
print(f'celdas nuevas en el construido: {nuevas}')
# every original cell must still be there, in order
j, perdidas = 0, []
for i, h in enumerate(ha):
    while j < len(hb) and hb[j] != h:
        j += 1
    if j >= len(hb):
        perdidas.append(i)
    else:
        j += 1
print(f'celdas del origen que sobreviven en orden: {len(ha) - len(perdidas)} de {len(ha)}'
      + (f' | PERDIDAS {perdidas}' if perdidas else ' | ninguna perdida'))

code_b = [i for i, (t, _) in enumerate(b) if t == 'code']
assert_pos = next(i for i in code_b if '_v66ag_analog.is_file()' in b[i][1])
p2_pos = next(i for i in nuevas if '[P-2]' in b[i][1])
p3_pos = next(i for i in nuevas if '[P-3]' in b[i][1])
print(f'\nP-2 en la posicion {p2_pos} | celda de los asserts en {assert_pos} | '
      f'P-3 en {p3_pos} de {len(b) - 1}')
code_between = [i for i in code_b if p2_pos < i < assert_pos]
print(f'celdas de codigo entre P-2 y los asserts: {len(code_between)} '
      f'({"correcto, P-2 corre justo antes" if not code_between else "MAL"})')
print(f'P-3 es la ultima celda: {"si" if p3_pos == len(b) - 1 else "NO"}')
sealed = next((i for i, (t, s) in enumerate(b) if t == 'code' and 'b85decode' in s
               and len(s) > 20000), None)
print(f'celda sellada (empaquetada, >20k) en {sealed}, intacta: '
      f'{"si" if sealed is not None and hb[sealed] in ha else "NO"}')
print(f'\nP-2 nunca lanza: {"try:" in b[p2_pos][1] and "except Exception:" in b[p2_pos][1]}')
print(f'P-3 nunca lanza: {"try:" in b[p3_pos][1] and "except Exception:" in b[p3_pos][1]}')

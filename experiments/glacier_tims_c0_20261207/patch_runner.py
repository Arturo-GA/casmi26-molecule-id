"""C0: copia del runner del paquete publico para el modo negativo (PROTOCOL 6), con su diff.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\patch_runner.py

Lee payload/casmi26-glacier/gl_runner.py como texto (no lo importa ni lo ejecuta) y escribe pod/gl_runner_neg.py con
dos cambios: el modo -1 cuenta como cubierto y los aductos [M-H]- y [M+CHO2]- (nombres de ms-pred) entran en la
cobertura. Todo lo demas (prediccion, consulta, similitud, lotes, salida) queda igual; el modo positivo sigue igual
(se puntua con el runner original). Escribe results/gl_runner_neg.diff.
"""
import difflib
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = HERE / 'payload' / 'casmi26-glacier' / 'gl_runner.py'
dst = HERE / 'pod' / 'gl_runner_neg.py'
s = src.read_text(encoding='utf-8')
REPS = [
    ("COV = ('[M+H]+', '[M+Na]+')\n",
     "COV = ('[M+H]+', '[M+Na]+')\nNEG_COV = ('[M-H]-', '[M+CHO2]-')          # C0 copy: negative-mode adducts (ms-pred names)\n"),
    ("    pos = (md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1'))\n"
     "    return bool(pos and sp.get('adduct') in COV)\n",
     "    pos = (md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1'))\n"
     "    neg = (md == -1) or (isinstance(md, str) and md.lower() in ('negative', 'neg', '-', '-1'))   # C0 copy\n"
     "    return bool((pos and sp.get('adduct') in COV) or (neg and sp.get('adduct') in NEG_COV))\n"),
]
t = s
for a, b in REPS:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
dst.write_text(t, encoding='utf-8', newline='\n')
diff = ''.join(difflib.unified_diff(s.splitlines(True), t.splitlines(True), 'casmi26-glacier/gl_runner.py', 'pod/gl_runner_neg.py'))
(HERE / 'results' / 'gl_runner_neg.diff').write_text(diff, encoding='utf-8', newline='\n')
print(diff)
print('original sha256', hashlib.sha256(s.encode()).hexdigest())
print('copy sha256', hashlib.sha256(t.encode()).hexdigest())

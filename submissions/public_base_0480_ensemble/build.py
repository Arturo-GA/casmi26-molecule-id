"""Genera kernel.py para la base publica 0.480 Neural Ensemble sobre el test real.

Por qué se genera en vez de escribirse a mano: el 0.480 difiere del 0.479 que ya tenemos fijado en
el dataset de entrada SOLO en dos celdas de codigo. En vez de subir otro notebook de 676 KB, el
kernel arranca del 0.479 fijado y sustituye esas dos celdas, cuyo contenido va embebido aqui en
base64 con su sha256. Asi la reproduccion es demostrable y no hace falta crear ningun dataset.

Comprobado antes de generar (ver PROTOCOL.txt): el blob congelado FROZEN_B64 y los tres modulos
(runner.py, neural_scores.py, consensus.py) son byte a byte identicos entre 0.479 y 0.480.

usage: .venv\\Scripts\\python.exe -I submissions\\public_base_0480_ensemble\\build.py
"""
import base64, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC_0479 = ROOT / 'research/review_20261101/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill.ipynb'
SRC_0480 = ROOT / 'research/review_20261103/alexchilton_0480/casmi26-lb-0-480-neural-ensemble.ipynb'
TEMPLATE = HERE / 'kernel_template.py'
TARGET = HERE / 'kernel.py'
# Pares (indice de celda de codigo en el 0.479, indice equivalente en el 0.480).
PAIRS = ((11, 12), (13, 14))


def code_cells(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    return {i: ''.join(c['source']) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code'}


def main():
    a, b = code_cells(SRC_0479), code_cells(SRC_0480)
    # El resto de las celdas de codigo tiene que coincidir en orden, o el parche de dos celdas no
    # reproduce el 0.480 y hay que parar.
    ia, ib = sorted(a), sorted(b)
    assert len(ia) == len(ib), (len(ia), len(ib))
    changed = {x for x, _ in PAIRS}
    for x, y in zip(ia, ib):
        if x in changed:
            continue
        assert a[x] == b[y], f'celda no contemplada difiere: 0479[{x}] vs 0480[{y}]'
    patch = {}
    for x, y in PAIRS:
        payload = b[y].encode('utf-8')
        patch[str(x)] = dict(b64=base64.b64encode(payload).decode('ascii'),
                             sha256=hashlib.sha256(payload).hexdigest(),
                             chars=len(b[y]), from_0480_cell=y)
    text = TEMPLATE.read_text(encoding='utf-8')
    marker = '__PATCH_JSON__'
    assert marker in text
    text = text.replace(marker, json.dumps(patch, indent=0).replace('\n', ''))
    text = text.replace('__SOURCE_0480_SHA256__', hashlib.sha256(SRC_0480.read_bytes()).hexdigest())
    TARGET.write_text(text, encoding='utf-8')
    compile(text, str(TARGET), 'exec')
    print('kernel.py generado:', TARGET, len(text), 'chars')
    print('celdas sustituidas:', {k: (v['chars'], v['sha256'][:16]) for k, v in patch.items()})
    print('sha256 del 0.480 de referencia:', hashlib.sha256(SRC_0480.read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()

"""EXP102: ¿casan las claves de los puntajes de negativos con los SMILES de la lista?

neg_fuse dio delta exactamente +0,00000 con 0 cabezas cambiadas. Eso puede significar dos cosas muy
distintas: que la fusion no mejora nada, o que ninguna candidata recibio puntaje porque las claves no
casan y el bucle se salto todo por min_covered. Hoy ya han salido cinco detectores mios que
encontraban cero y lo reportaban como cero, asi que esto se comprueba antes de escribir el informe.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
D = HERE / 'neg_v9'
W = R / 'exp100/out/w_base'


def load(p):
    raw = json.loads(p.read_text(encoding='utf-8'))
    return raw.get('scores') or raw


ice = load(D / 'ice_neg_out.json')
gl = load(D / 'gl_neg_out.json')
sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))

print(f'moleculas con puntaje: ice {len(ice)} | gl {len(gl)}')
m0 = next(iter(ice))
print(f'\nejemplo {m0}: {len(ice[m0])} candidatas puntuadas')
print('  3 claves del puntaje:', list(ice[m0])[:3])
print('  3 SMILES de la lista:', lists.get(m0, [])[:3])

casan_smiles = casan_claves = nada = 0
for m, sc in ice.items():
    smis = lists.get(m, [])[:25]
    a = sum(1 for s in smis if s in sc)
    b = sum(1 for s in smis if p7.mk(s) in sc)
    if a:
        casan_smiles += 1
    elif b:
        casan_claves += 1
    else:
        nada += 1
print(f'\nde {len(ice)} moleculas con puntaje: casan por SMILES {casan_smiles} | '
      f'casan por InChIKey14 {casan_claves} | NO casan {nada}')

# how many of the 25 get a score, where they do match at all
tot = con = 0
for m, sc in ice.items():
    for s in lists.get(m, [])[:25]:
        tot += 1
        if s in sc or p7.mk(s) in sc:
            con += 1
print(f'candidatas de esas listas: {tot} | con puntaje {con} ({con / max(tot, 1):.1%})')

limpias = [m for m in ice if m in lab and lab[m][1] != 'np250']
print(f'\nmoleculas con puntaje que son limpias: {len(limpias)}')
for m in limpias[:12]:
    smis = lists.get(m, [])[:25]
    con_m = sum(1 for s in smis if s in ice[m] or p7.mk(s) in ice[m])
    pos = [p7.mk(s) for s in smis].index(lab[m][0]) + 1 \
        if lab[m][0] in [p7.mk(s) for s in smis] else None
    print(f'  {m} {lab[m][2]:8s} candidatas {len(smis):2d} | con puntaje {con_m:2d} | '
          f'verdad en el puesto {pos}')

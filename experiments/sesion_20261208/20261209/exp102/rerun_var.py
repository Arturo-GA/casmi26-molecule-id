"""EXP102: does the same pipeline score differently on two runs? And which near-twins split widely?

Two separate questions:
  (1) identical resubmissions - same notebook, same description - with different public scores. That
      would be direct evidence of a non-deterministic or time-guarded pipeline.
  (2) pairs whose descriptions differ by one small layer but whose public scores differ by >= 0,02.
      Those are candidates for a degraded rerun rather than a real effect of the layer.
Both read only the ledger; neither can prove a cause, so the output is a list to inspect, not a
verdict.
"""
import csv
import itertools
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
P = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\nocturno\envios_kaggle.txt')

filas = []
with P.open(encoding='utf-8-sig', newline='') as f:
    for r in csv.DictReader(f):
        if not (r.get('ref') or '').strip():
            continue
        try:
            s = float(r['publicScore']) if (r.get('publicScore') or '').strip() else None
        except ValueError:
            s = None
        filas.append({'ref': r['ref'].strip(), 'fecha': (r.get('date') or '')[:16],
                      'desc': (r.get('description') or '').strip(), 'pub': s})
print(f'{len(filas)} envios leidos | con puntaje {sum(1 for x in filas if x["pub"] is not None)}')


def norm(t):
    """Lowercase, strip punctuation and numbers so two phrasings of the same thing collapse."""
    return re.sub(r'[^a-z ]+', ' ', t.lower()).split()


print('\n=== (1) misma descripcion, puntajes distintos ===')
# The first version of this matched 14 "pairs" that were all empty descriptions against each other:
# '' == '' is true. Fourth time today that a detector of mine found nothing and reported something,
# so the emptiness check is explicit and loud here.
sin_desc = [x['ref'] for x in filas if not x['desc']]
print(f'  envios sin descripcion, excluidos de esta comparacion: {len(sin_desc)} {sin_desc}')
hubo = False
for a, b in itertools.combinations([x for x in filas
                                    if x['pub'] is not None and x['desc']], 2):
    if a['desc'] == b['desc'] and a['pub'] != b['pub']:
        hubo = True
        print(f'  {a["ref"]} {a["pub"]:.3f} ({a["fecha"]})  vs  {b["ref"]} {b["pub"]:.3f} '
              f'({b["fecha"]})\n     «{a["desc"][:130]}»')
if not hubo:
    print('  ninguna. No hay ningun reenvio identico con dos puntajes, '
          'asi que el ledger no prueba variabilidad entre corridas.')

print('\n=== (2) descripciones casi iguales con publicos separados por >= 0,02 ===')
con = [x for x in filas if x['pub'] is not None]
pares = []
for a, b in itertools.combinations(con, 2):
    pa, pb = set(norm(a['desc'])), set(norm(b['desc']))
    if not pa or not pb:
        continue
    jac = len(pa & pb) / len(pa | pb)
    d = abs(a['pub'] - b['pub'])
    if jac >= 0.55 and d >= 0.02:
        pares.append((jac, d, a, b))
for jac, d, a, b in sorted(pares, key=lambda x: -x[0]):
    print(f'  parecido {jac:.2f} | salto {d:.3f}')
    print(f'    {a["ref"]} {a["pub"]:.3f}  «{a["desc"][:120]}»')
    print(f'    {b["ref"]} {b["pub"]:.3f}  «{b["desc"][:120]}»')
if not pares:
    print('  ninguna pareja pasa los dos filtros.')

print('\n=== reenvios declarados como tales en su propia descripcion ===')
# 59557213 says "Exp19 retry 1. Same verified v2 as 59556794 after Kaggle system error", i.e. the
# ledger itself names a resubmission of the same artefact. That is the one real pair to compare.
por_ref = {x['ref']: x for x in filas}
for x in filas:
    for ref in re.findall(r'\b(59\d{6}|58\d{6})\b', x['desc']):
        otro = por_ref.get(ref)
        if not otro:
            print(f'  {x["ref"]} cita {ref}, que no esta en el ledger (puede ser un dataset o un '
                  f'kernel, no un envio)')
            continue
        pa = f'{x["pub"]:.3f}' if x['pub'] is not None else 'sin puntaje'
        pb = f'{otro["pub"]:.3f}' if otro['pub'] is not None else 'sin puntaje'
        print(f'  {x["ref"]} ({pa}) cita a {ref} ({pb}) | «{x["desc"][:110]}»')

print('\n=== todos los puntajes, de mayor a menor ===')
for x in sorted(con, key=lambda y: -y['pub'])[:18]:
    print(f'  {x["pub"]:.3f}  {x["ref"]}  {x["fecha"]}  {x["desc"][:95]}')

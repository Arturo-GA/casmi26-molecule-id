"""EXP102: refresh the submission ledger and print the picture that matters for the two finals.

nocturno/envios_kaggle.txt had stopped on 9 December, so it was missing every submission since -
including 59637501, the 0.532 that is our best public score and one of the two finals Arturo has to
mark himself on the 14th. A ledger that lags is worse than none when the decision reads from it.

This only rewrites that file from the API and prints a summary. It submits nothing and selects
nothing: marking the finals is Arturo's, in the browser.
"""
import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
API = Path(sys.argv[1])
OUT = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\nocturno\envios_kaggle.txt')

# utf-8-sig, not utf-8: the CLI writes a BOM, which turns the first column's key into '﻿ref'
# and makes every r.get('ref') None. I wrote the file before checking the parse and emptied the
# ledger - the same silent-failure shape as the adduct regex. Now it refuses to write on zero rows.
rows = list(csv.DictReader(io.StringIO(API.read_text(encoding='utf-8-sig'))))
rows = [r for r in rows if r.get('ref')]
print(f'{len(rows)} envios desde la API')
if len(rows) < 50:
    raise SystemExit(f'solo {len(rows)} filas parseadas: no reescribo el libro')

OUT.write_text('ref,fileName,date,description,status,publicScore,privateScore\n' +
                ''.join(f'\n{r["ref"]},{r["fileName"]},{r["date"]},'
                        f'"{(r["description"] or "").replace(chr(34), chr(34) * 2)}",'
                        f'{r["status"]},{r["publicScore"]},{r["privateScore"]}\n'
                        for r in rows), encoding='utf-8')
print('libro reescrito:', OUT)


def score(r):
    try:
        return float(r['publicScore'])
    except Exception:
        return None


hoy = datetime.now(timezone.utc).strftime('%Y-%m-%d')
print(f'\n--- envios de hoy ({hoy} UTC) ---')
for r in rows:
    if r['date'].startswith(hoy):
        print(f'  {r["ref"]} {r["date"][11:16]} | {r["status"].split(".")[-1]:9s} | '
              f'{r["publicScore"] or "sin puntaje":11s} | {(r["description"] or "")[:72]}')

print('\n--- los diez mejores por puntaje publico ---')
con = sorted((r for r in rows if score(r) is not None), key=score, reverse=True)
for r in con[:10]:
    print(f'  {r["publicScore"]:>6s} | {r["ref"]} | {r["date"][:10]} | '
          f'{(r["description"] or "sin descripcion")[:78]}')

pend = [r for r in rows if r['status'].endswith('PENDING')]
print(f'\n{len(pend)} pendientes de puntaje: ' + ', '.join(r['ref'] for r in pend))
print(f'{sum(1 for r in rows if r["date"].startswith(hoy))} envios usados hoy de 5')

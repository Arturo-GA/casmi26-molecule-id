"""EXP102 paso 1: cuantas de las 25 candidatas puntua realmente cada canal jn4 en el replay de A.

Motivo: en exp98/iter17_cell.py:819, _zscore_dict_for_cands admite un canal con solo 2 candidatas
puntuadas (ok.sum() >= 2) y sd >= 1e-9. Un canal asi emite practicamente +-1 y entra en la fusion con
su peso completo, y los cuatro canales jn4 juntos pesan alpha_jn = 0,45. Si hay una cola de canales
con 2-4 candidatas presentes, subir ese minimo es una palanca de una linea.

Los canales son v10 (0,48), v9 (0,22), cp (0,16) y v11 (0,14), y la auditoria de A ya dice que el
cache tiene 607, 607, 601 y 607 moleculas. Lo que la auditoria NO dice es cuantas CANDIDATAS puntua
cada canal en cada lista, que es justo lo que decide si la palanca existe.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(__file__).resolve().parent.parent
W = R / 'exp100/out/w_base'
DUMP = W / 'neon17_dump.pkl'
PESOS = (('v10', 0.48), ('v9', 0.22), ('cp', 0.16), ('v11', 0.14))


def main():
    if not DUMP.is_file():
        print(f'no existe {DUMP}')
        return
    with open(DUMP, 'rb') as fh:
        d = pickle.load(fh)
    print(f'{DUMP.name}: tipo {type(d).__name__}')
    if isinstance(d, dict):
        for k, v in list(d.items())[:14]:
            n = len(v) if hasattr(v, '__len__') else '-'
            print(f'  clave {k!r:28s} tipo {type(v).__name__:12s} n={n}')
    cache = None
    if isinstance(d, dict):
        if all(k in d for k, _ in PESOS):
            cache = d
        else:
            for k, v in d.items():
                if isinstance(v, dict) and all(c in v for c, _ in PESOS):
                    cache = v
                    print(f'  -> el cache jn4 esta en {k!r}')
                    break
    if cache is None:
        print('\nno encuentro el cache jn4 en el dump: paso 1 no se puede hacer con este fichero')
        return

    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission_arm1.csv', dtype=str, keep_default_na=False)
    listas = {m: s.split(';')[:25] for m, s in sub.iloc[:, :2].values if m in lab}
    limpias = {m for m in listas if lab[m][1] != 'np250'}
    qt = pd.read_parquet(W / 'effective_query_spectra.parquet',
                         columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in qt.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}

    POB = {'607 completo': set(listas),
           '357 limpias': limpias,
           '74 timsTOF limpias': {m for m in limpias if m in tims}}

    BINS = [(0, 1), (2, 2), (3, 4), (5, 8), (9, 13), (14, 24), (25, 25)]

    def etiqueta(lo, hi):
        if lo == hi:
            return f'{lo}'
        if hi == 1:
            return '0-1 (canal descartado)'
        return f'{lo}-{hi}'

    for nom, ms in POB.items():
        print(f'\n=== {nom}: n={len(ms)}')
        print(f'  {"canal":6s} {"peso":>5s} ' + ' '.join(f'{etiqueta(a, b):>22s}'
                                                         for a, b in BINS))
        tot_cola = 0
        for c, w in PESOS:
            sc = cache.get(c) or {}
            cuentas = [0] * len(BINS)
            for m in ms:
                dd = sc.get(m) or {}
                ok = 0
                vals = []
                for s in listas[m]:
                    v = dd.get(s)
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        ok += 1
                        vals.append(fv)
                # replica la condicion exacta de _zscore_dict_for_cands
                entra = ok >= 2 and len(vals) > 1 and float(pd.Series(vals).std(ddof=0)) >= 1e-9
                b = 0 if not entra else next(i for i, (a, z) in enumerate(BINS) if a <= ok <= z)
                cuentas[b] += 1
            fila = ' '.join(f'{x:22d}' for x in cuentas)
            print(f'  {c:6s} {w:5.2f} {fila}')
            tot_cola += cuentas[1] + cuentas[2]
        print(f'  canales en la cola de 2-4 candidatas: {tot_cola} de {len(ms) * 4} '
              f'({100.0 * tot_cola / max(len(ms) * 4, 1):.2f} %)')


if __name__ == '__main__':
    main()

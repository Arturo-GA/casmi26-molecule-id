"""Fusiona el volcado fresco de la API de Kaggle con un libro de envios ya existente, SIN perder
entradas. La API solo devuelve los ultimos 50 envios, asi que un volcado crudo borraria los mas
antiguos; aqui cada ref se actualiza si viene en el volcado y se conserva tal cual si no.

Uso: libro_merge.py <volcado.csv> <libro.txt>
"""
import re
import sys
from pathlib import Path

REF = re.compile(r'^(\d+),')


def filas(texto):
    cab, out = [], []
    for ln in texto.splitlines():
        m = REF.match(ln)
        if m:
            out.append((m.group(1), ln))
        elif ln.strip() and not out:
            cab.append(ln)
    return cab, out


def main():
    volc = Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace')
    libro = Path(sys.argv[2])
    cab_v, fil_v = filas(volc)
    cab_l, fil_l = filas(libro.read_text(encoding='utf-8', errors='replace'))
    nuevo = dict(fil_v)
    vistos = set()
    salida = []
    for ref, ln in fil_l:                      # orden original del libro
        salida.append((ref, nuevo.get(ref, ln)))
        vistos.add(ref)
    extra = [(r, l) for r, l in fil_v if r not in vistos]
    salida = extra + salida                    # los nuevos van arriba, como la API
    cab = cab_l or cab_v
    libro.write_text('\n'.join(cab + [''] + [l for _, l in salida]) + '\n',
                     encoding='utf-8')
    act = sum(1 for r, _ in fil_l if r in nuevo)
    print(f'{libro.name}: antes {len(fil_l)} | volcado {len(fil_v)} | '
          f'ahora {len(salida)} | actualizadas {act} | nuevas {len(extra)} | perdidas 0')


if __name__ == '__main__':
    main()

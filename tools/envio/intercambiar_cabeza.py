#!/usr/bin/env python3
"""Fabrica un segundo final B a partir de A intercambiando los puestos 1 y 2 (ronda 49).

Es la unica operacion que produce divergencia DE CABEZA sin tocar ningun otro puesto: el resto de
la lista se queda exactamente igual, asi que el coste por molecula intercambiada es 0.5*(p1-p2),
donde p1 y p2 son la probabilidad de que la verdad estuviera en el puesto 1 y en el 2 *dentro del
subconjunto que se intercambia*. En el subconjunto de margen casi nulo, p1 ~ p2 y el coste ~ 0.

Escribe un archivo NUEVO y se niega a sobrescribir. El original no se toca.

    python intercambiar_cabeza.py A.csv ids.txt B.csv
    python intercambiar_cabeza.py A.csv margenes.csv B.csv --frac 0.20

ids.txt: un molecule_id por linea (los que se intercambian).
margenes.csv: columnas molecule_id,margen -> se intercambia la fraccion con MENOR margen.
"""
import sys, csv, os, argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entrada'); ap.add_argument('seleccion'); ap.add_argument('salida')
    ap.add_argument('--frac', type=float, default=None,
                    help='si seleccion es un CSV molecule_id,margen: fraccion de menor margen a intercambiar')
    a = ap.parse_args()
    if os.path.exists(a.salida):
        print(f'FATAL: {a.salida} ya existe; no sobrescribo'); return 1

    if a.frac is not None:
        filas = list(csv.DictReader(open(a.seleccion, newline='', encoding='utf-8')))
        if 'molecule_id' not in filas[0] or 'margen' not in filas[0]:
            print('FATAL: el CSV de margenes necesita columnas molecule_id,margen'); return 1
        filas.sort(key=lambda r: float(r['margen']))
        k = int(round(a.frac*len(filas)))
        ids = {r['molecule_id'] for r in filas[:k]}
        print(f'{len(filas)} margenes leidos; se intercambian los {k} de menor margen '
              f'(corte en margen = {filas[k-1]["margen"] if k else "n/a"})')
    else:
        ids = {l.strip() for l in open(a.seleccion, encoding='utf-8') if l.strip()}
        print(f'{len(ids)} molecule_id en la lista de intercambio')

    rows = list(csv.DictReader(open(a.entrada, newline='', encoding='utf-8')))
    hechos = cortas = 0
    out = []
    for r in rows:
        cands = [c.strip() for c in str(r['smiles']).split(';')]
        cands = [c for c in cands if c]
        if r['molecule_id'] in ids:
            if len(cands) >= 2:
                cands[0], cands[1] = cands[1], cands[0]; hechos += 1
            else:
                cortas += 1
        out.append({'molecule_id': r['molecule_id'], 'smiles': ';'.join(cands)})

    with open(a.salida, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['molecule_id', 'smiles']); w.writeheader(); w.writerows(out)

    no_vistos = ids - {r['molecule_id'] for r in rows}
    print(f'filas: {len(rows)}; cabezas intercambiadas: {hechos}')
    if cortas: print(f'AVISO: {cortas} filas seleccionadas tenian menos de 2 candidatos: sin tocar')
    if no_vistos: print(f'AVISO: {len(no_vistos)} ids de la seleccion no estan en el envio')
    print(f'divergencia de cabeza frente al original: {hechos}/{len(rows)} = {100*hechos/max(1,len(rows)):.1f} %')
    print(f'escrito: {a.salida}  (el original no se ha tocado)')
    print('Siguiente: validar_envio.py sobre la salida, y divergencia_envios.py entre A y B.')
    return 0

if __name__ == '__main__':
    sys.exit(main())

"""EXP102: mediana de picos por biblioteca en train y en test.

La afirmacion externa que se contrasta: el test tendria una mediana de ~230 picos, el timsTOF del
train ~138 y el resto de bibliotecas ~20. Si es cierto, comparar un espectro de test con una
referencia de otra biblioteca castiga por densidad y no por quimica.

Nota de esquema: train.parquet trae num_peaks, test.parquet no, y ademas tiene tres columnas que se
llaman todas 'element' (los m/z, las intensidades y algo mas). Por eso se lee con pyarrow por
posicion y no con pandas por nombre.
"""
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(__file__).resolve().parent.parent
TRAIN = R / 'exp92/np_input/comp/train.parquet'
TEST = R / 'exp92/np_input/comp/test.parquet'


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return float('nan')
    return float(xs[n // 2]) if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def tabla(titulo, grupos):
    print(f'\n  {titulo}')
    print(f'    {"valor":44s} {"mediana":>8s} {"media":>8s} {"n":>9s}')
    for k, v in sorted(grupos.items(), key=lambda kv: -len(kv[1]))[:20]:
        print(f'    {str(k)[:44]:44s} {med(v):8.0f} {sum(v) / len(v):8.1f} {len(v):9d}')


def main():
    # ---- train: num_peaks existe
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'instrument_type', 'num_peaks', 'adduct'])
    lib = t.column('ingest_lib').to_pylist()
    ins = t.column('instrument_type').to_pylist()
    npk = t.column('num_peaks').to_pylist()
    npk = [int(x) if x is not None else 0 for x in npk]
    print(f'=== train: {len(npk)} espectros | mediana global {med(npk):.0f} | '
          f'media {sum(npk) / len(npk):.1f}')
    g = {}
    for a, b in zip(lib, npk):
        g.setdefault(a, []).append(b)
    tabla('por ingest_lib:', g)
    g = {}
    for a, b in zip(ins, npk):
        g.setdefault(a, []).append(b)
    tabla('por instrument_type:', g)
    tt = [b for a, b in zip(ins, npk) if a and 'tims' in str(a).lower()]
    rr = [b for a, b in zip(ins, npk) if not (a and 'tims' in str(a).lower())]
    print(f'\n  timsTOF del train:    n={len(tt):8d} | mediana {med(tt):6.0f} | '
          f'media {sum(tt) / max(len(tt), 1):7.1f}')
    print(f'  no timsTOF del train: n={len(rr):8d} | mediana {med(rr):6.0f} | '
          f'media {sum(rr) / max(len(rr), 1):7.1f}')
    # las bibliotecas timsTOF, por nombre
    g = {}
    for a, b, c in zip(lib, npk, ins):
        if c and 'tims' in str(c).lower():
            g.setdefault(a, []).append(b)
    tabla('ingest_lib de los espectros timsTOF:', g)

    # ---- test: hay que contar los picos a mano
    tb = pq.read_table(TEST)
    listas = [i for i, f in enumerate(tb.schema)
              if str(f.type).startswith('list') or str(f.type).startswith('large_list')]
    print(f'\n=== test: {tb.num_rows} espectros | columnas de lista en posiciones {listas} '
          f'({[tb.schema[i].name for i in listas]})')
    if not listas:
        print('  no hay columnas de lista: no puedo contar picos')
        return
    col = tb.column(listas[0]).to_pylist()
    npt = [len(x) if x is not None else 0 for x in col]
    print(f'  mediana global {med(npt):.0f} | media {sum(npt) / len(npt):.1f} | '
          f'min {min(npt)} | max {max(npt)}')
    for nombre in ('instrument_type', 'adduct', 'ionization_mode'):
        if nombre in tb.schema.names:
            vals = tb.column(nombre).to_pylist()
            g = {}
            for a, b in zip(vals, npt):
                g.setdefault(a, []).append(b)
            tabla(f'por {nombre}:', g)


if __name__ == '__main__':
    main()

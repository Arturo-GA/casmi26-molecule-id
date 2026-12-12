"""EXP102 / I69-A: which libraries in train were measured on timsTOF, and how many structures.

Read-only census over train.parquet (3.85 GB), by column projection so the spectra never load. The
question behind it: the visible test is 100 % timsTOF while our clean panel is 79 % other
instruments, so a panel built from timsTOF structures in train would match the competition's
population far better than the one we have.
"""
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI')
TRAIN = R / 'exp92/np_input/comp/train.parquet'

f = pq.ParquetFile(TRAIN)
cols = f.schema_arrow.names
print(f'train.parquet: {f.metadata.num_rows} filas, {len(cols)} columnas')
print('columnas:', cols)

lib = next((c for c in cols if 'ingest' in c.lower() or c.lower() in ('library', 'source')), None)
ins = next((c for c in cols if 'instrument' in c.lower()), None)
key = next((c for c in cols if 'inchikey14' in c.lower()), None)
print(f'\nuso: biblioteca={lib!r} instrumento={ins!r} clave={key!r}')
if not (lib and ins and key):
    raise SystemExit('faltan columnas: el censo no se puede hacer y no lo invento')

import pandas as pd  # noqa: E402

d = pd.read_parquet(TRAIN, columns=[lib, ins, key])
d[lib] = d[lib].astype(str)
d[ins] = d[ins].astype(str)
print(f'leidas {len(d)} filas\n')

g = d.groupby([lib, ins]).agg(espectros=(key, 'size'), estructuras=(key, 'nunique'))
g = g.sort_values('espectros', ascending=False)
print('--- biblioteca x instrumento (las 30 mayores) ---')
print(g.head(30).to_string())

d['tims'] = d[ins].str.lower().str.contains('tims')
print('\n--- por biblioteca: estructuras unicas, y cuantas medidas en timsTOF ---')
tot = d.groupby(lib)[key].nunique()
tim = d[d.tims].groupby(lib)[key].nunique()
res = pd.DataFrame({'estructuras': tot, 'en timsTOF': tim}).fillna(0).astype(int)
res['%'] = (res['en timsTOF'] / res['estructuras'] * 100).round(1)
print(res.sort_values('en timsTOF', ascending=False).to_string())

print('\n--- las cuatro que pides ---')
for nombre in ('riken', 'gnps', 'massbank', 'mona'):
    filas = [i for i in res.index if nombre in str(i).lower()]
    if not filas:
        print(f'  {nombre:9s} no aparece con ese nombre en {lib}')
        continue
    for i in filas:
        print(f'  {str(i):22s} estructuras {res.loc[i, "estructuras"]:7d} | '
              f'en timsTOF {res.loc[i, "en timsTOF"]:7d} ({res.loc[i, "%"]}%)')

print(f'\ntotal de estructuras distintas en timsTOF: {d[d.tims][key].nunique()}')
print(f'instrumentos distintos: {d[ins].nunique()}')
print('\n--- instrumentos mas frecuentes ---')
print(d[ins].value_counts().head(12).to_string())

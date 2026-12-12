"""EXP102: the detailed VT breakdown, and which populations the trio +0,025/+0,010/+0,036 names.

Three things get separated here that were being blurred:
  - molecules with ANY rank change (the truth moved position at all),
  - head changes (rank 1 differs),
  - delta MRR.
The "12 molecules" I quoted earlier was HEAD-CHANGE count on the 74 timsTOF, and saying "molecules"
for it was sloppy; the three columns below replace that phrasing for good.

It also hunts for the replay whose deltas against B reproduce +0,025/+0,010/+0,036, the trio written
in 59704742's own description, so the three populations can be named with their n instead of guessed.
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
SPEC = R / 'exp100/out/w_base/effective_query_spectra.parquet'
F = {
    'arm1': R / 'exp100/out/w_base/submission_arm1.csv',
    'B': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'novt': R / 'exp100/out/w_novt/submission_arm1.csv',
    'C': R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv',
}


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in F.items()}
    sp = pd.read_parquet(SPEC, columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    def pos(keys, t):
        return keys.index(t) if t in keys else None

    POBL = [
        ('357 limpias', [m for m, v in lab.items() if v[1] != 'np250']),
        ('74 timsTOF', [m for m, v in lab.items() if v[1] != 'np250' and m in tims]),
        ('283 no timsTOF', [m for m, v in lab.items() if v[1] != 'np250' and m not in tims]),
        ('np250', [m for m, v in lab.items() if v[1] == 'np250']),
        ('p294', [m for m, v in lab.items() if v[1] == 'p294']),
        ('p63', [m for m, v in lab.items() if v[1] == 'p63']),
        ('607 completo', list(lab)),
    ]

    print('mov = moleculas cuya verdad cambia de posicion | cab = cambios de cabeza (rango 1)\n')
    for base, top in (('arm1', 'novt'), ('arm1', 'B'), ('B', 'C'), ('arm1', 'C'), ('B', 'novt')):
        print(f'--- {top} frente a {base} ---')
        for nombre, ms in POBL:
            ms = [m for m in ms if m in L[base] and m in L[top]]
            if not ms:
                continue
            mov = [m for m in ms if pos(L[base][m], lab[m][0]) != pos(L[top][m], lab[m][0])]
            cab = [m for m in ms if L[base][m][:1] != L[top][m][:1]]
            dm = sum(rr(L[top][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms) / len(ms)
            print(f'  {nombre:15s} n={len(ms):4d} | mov {len(mov):4d} | cab {len(cab):4d} | '
                  f'dMRR {dm:+.5f}')
        print()

    print('--- |delta rango reciproco| por subpanel, sin VT frente a arm1 ---')
    print(f'{"subpanel":10s} {"n":>4s} {"movidas":>8s} {"suma |d|":>10s} {"media por movida":>17s}')
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext', 'np250'):
        ms = [m for m, v in lab.items() if v[2] == pn]
        ds = [abs(rr(L['novt'][m], lab[m][0]) - rr(L['arm1'][m], lab[m][0])) for m in ms]
        movidas = [x for x in ds if x > 0]
        s = sum(ds)
        print(f'{pn:10s} {len(ms):4d} {len(movidas):8d} {s:10.5f} '
              f'{(s / len(movidas) if movidas else 0):17.5f}')

    print('\n--- mismo desglose para B frente a arm1 ---')
    print(f'{"subpanel":10s} {"n":>4s} {"movidas":>8s} {"suma |d|":>10s} {"media por movida":>17s}')
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext', 'np250'):
        ms = [m for m, v in lab.items() if v[2] == pn]
        ds = [abs(rr(L['B'][m], lab[m][0]) - rr(L['arm1'][m], lab[m][0])) for m in ms]
        movidas = [x for x in ds if x > 0]
        s = sum(ds)
        print(f'{pn:10s} {len(ms):4d} {len(movidas):8d} {s:10.5f} '
              f'{(s / len(movidas) if movidas else 0):17.5f}')

    print('\n--- busco el replay cuyos deltas frente a B dan +0,025 / +0,010 / +0,036 ---')
    objetivo = (0.025, 0.010, 0.036)
    grupos = [('p294', [m for m, v in lab.items() if v[1] == 'p294']),
              ('np250', [m for m, v in lab.items() if v[1] == 'np250']),
              ('p63', [m for m, v in lab.items() if v[1] == 'p63']),
              ('357 limpias', [m for m, v in lab.items() if v[1] != 'np250'])]
    for p in sorted(R.glob('exp100/out/*/submission*.csv')):
        try:
            with p.open(encoding='utf-8') as f:
                if sum(1 for _ in f) != 608:
                    continue
            X = lists_of(p)
        except Exception:
            continue
        for ref in ('B', 'arm1'):
            ds = []
            for _nm, ms in grupos[:3]:
                ms = [m for m in ms if m in X and m in L[ref]]
                ds.append(sum(rr(X[m], lab[m][0]) - rr(L[ref][m], lab[m][0])
                              for m in ms) / max(len(ms), 1))
            if all(abs(a - b) < 0.0015 for a, b in zip(ds, objetivo)):
                print(f'  COINCIDE contra {ref}: {p.relative_to(R)} -> '
                      f'{ds[0]:+.5f} / {ds[1]:+.5f} / {ds[2]:+.5f}')
    print('  (sin coincidencias impresas = ningun replay local reproduce el trio)')
    for ref in ('B', 'arm1'):
        ds = []
        for _nm, ms in grupos[:3]:
            ms = [m for m in ms if m in L['novt'] and m in L[ref]]
            ds.append(sum(rr(L['novt'][m], lab[m][0]) - rr(L[ref][m], lab[m][0])
                          for m in ms) / max(len(ms), 1))
        print(f'  sin VT contra {ref}: p294 {ds[0]:+.5f} | np250 {ds[1]:+.5f} | p63 {ds[2]:+.5f}')
    print(f'  tamanos: p294 {len(grupos[0][1])} | np250 {len(grupos[1][1])} | '
          f'p63 {len(grupos[2][1])}')


if __name__ == '__main__':
    main()

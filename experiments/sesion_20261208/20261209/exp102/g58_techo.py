"""EXP102 / G58a, paso 0: el techo de un simulador PERFECTO sobre las 49 moleculas ciegas.

FIORA solo puede ayudar donde ICE y GLACIER no ven, y eso son las moleculas cuyo aducto queda fuera
de COV = ('[M+H]+', '[M+Na]+'). Antes de clonar FIORA y medir su coste conviene saber cuanto se puede
ganar COMO MAXIMO ahi. Se calcula poniendo la verdad en el puesto 1 de esas moleculas y dejando el
resto intacto: ningun simulador, por bueno que sea, puede pasar de eso.

Mismo metodo que cerro F57 con un techo de +0,0012.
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
COV = ('[M+H]+', '[M+Na]+')
SUB = R / 'exp100/out/w_base/submission_arm1.csv'


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sp = pd.read_parquet(R / 'exp100/out/w_base/effective_query_spectra.parquet',
                         columns=['molecule_id', 'adduct', 'instrument_type'])
    aductos = {m: set(g.adduct) for m, g in sp.groupby('molecule_id')}
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}
    ciegas = {m for m, a in aductos.items() if not (a & set(COV))}
    print(f'COV = {COV}')
    print(f'moleculas con espectro: {len(aductos)} | cubiertas {len(aductos) - len(ciegas)} | '
          f'ciegas {len(ciegas)}')
    rep = {}
    for m in ciegas:
        for a in aductos[m]:
            rep[a] = rep.get(a, 0) + 1
    print(f'aductos de las ciegas: {dict(sorted(rep.items(), key=lambda x: -x[1]))}')
    print(f'ciegas limpias: {sum(1 for m in ciegas if lab[m][1] != "np250")} | '
          f'ciegas timsTOF: {sum(1 for m in ciegas if m in tims)}')

    d = pd.read_csv(SUB, dtype=str, keep_default_na=False)
    L = {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    print('\n--- techo de un simulador PERFECTO sobre las ciegas (verdad al puesto 1) ---')
    for nombre, ms in (('607 completo', list(lab)),
                       ('357 limpias', [m for m, v in lab.items() if v[1] != 'np250']),
                       ('74 timsTOF', [m for m, v in lab.items()
                                       if v[1] != 'np250' and m in tims]),
                       ('np250', [m for m, v in lab.items() if v[1] == 'np250'])):
        ms = [m for m in ms if m in L]
        antes = sum(rr(L[m], lab[m][0]) for m in ms) / len(ms)
        # perfect only where it can act: the truth must already be in the list, since a simulator
        # scores candidates and cannot invent one that is not there
        after = sum((1.0 if (m in ciegas and lab[m][0] in L[m]) else rr(L[m], lab[m][0]))
                    for m in ms) / len(ms)
        n_act = sum(1 for m in ms if m in ciegas and lab[m][0] in L[m])
        print(f'  {nombre:13s} n={len(ms):4d} | MRR {antes:.5f} -> {after:.5f} | '
              f'techo {after - antes:+.5f} | actua sobre {n_act} moleculas')

    # and the harder bound: perfect even on the blind whose truth is NOT in the list
    print('\n--- variante irreal: perfecto incluso donde la verdad no esta en la lista ---')
    for nombre, ms in (('607 completo', list(lab)),
                       ('357 limpias', [m for m, v in lab.items() if v[1] != 'np250'])):
        ms = [m for m in ms if m in L]
        antes = sum(rr(L[m], lab[m][0]) for m in ms) / len(ms)
        after = sum((1.0 if m in ciegas else rr(L[m], lab[m][0])) for m in ms) / len(ms)
        print(f'  {nombre:13s} n={len(ms):4d} | techo {after - antes:+.5f}')


if __name__ == '__main__':
    main()

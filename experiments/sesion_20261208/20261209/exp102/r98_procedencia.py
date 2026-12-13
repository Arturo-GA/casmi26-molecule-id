"""EXP102 / R98: reordenamiento estable por procedencia.

Cada lista final se parte en dos grupos conservando el orden relativo: primero las candidatas cuya
InChIKey14 aparece en la lista de motor de ESA consulta (eng_lists.json del mismo replay), despues
las forasteras. No se anade ni se quita nada, asi que el conteo de verdades «fuera del top 25» no
puede cambiar: esto solo puede mover de puesto.

eng_lists.json es {molecule_id: {'smiles': [...]}}. Lo anoto porque mi lector de c72_clases.py
esperaba una cadena en la clave 'smiles' y encontro una lista, devolvio cero candidatas y no aviso:
por eso ahi la clase 2 salio 276 en vez de las 299 de exp93.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
BOOT = 4000
REPLAYS = {'A (arm1)': 'w_base', 'B (arm1 sin STRAT)': 'w_nostrat'}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sp = pd.read_parquet(R / 'exp100/out/w_base/effective_query_spectra.parquet',
                         columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}
    rnd = random.Random(20261213)

    for nombre, carpeta in REPLAYS.items():
        sub = R / 'exp100/out' / carpeta / 'submission_arm1.csv'
        eng = R / 'exp100/out' / carpeta / 'eng_lists.json'
        if not eng.is_file():
            print(f'{nombre}: NO existe {eng.relative_to(R)}; no lo reconstruyo')
            continue
        d = pd.read_csv(sub, dtype=str, keep_default_na=False)
        E = json.loads(eng.read_text(encoding='utf-8'))
        motor = {}
        for m, v in E.items():
            smis = v.get('smiles') if isinstance(v, dict) else v
            motor[m] = {p7.mk(s) for s in (smis or []) if isinstance(s, str)}
        print(f'\n=== {nombre} ===')
        print(f'  eng_lists: {len(motor)} consultas | claves de motor por consulta: media '
              f'{sum(len(v) for v in motor.values()) / max(len(motor), 1):.1f}')

        antes, despues, foras, tot = {}, {}, {}, {}
        for mid, s in d.iloc[:, :2].values:
            if mid not in lab:
                continue
            ks = [p7.mk(x) for x in s.split(';')][:25]
            dentro = [k for k in ks if k in motor.get(mid, ())]
            fuera = [k for k in ks if k not in motor.get(mid, ())]
            antes[mid] = ks
            despues[mid] = dentro + fuera
            foras[mid] = len(fuera)
            tot[mid] = len(ks)

        def rr(keys, t):
            return 1. / (keys.index(t) + 1) if t in keys else 0.

        grupos = [('357 limpias', [m for m in antes if lab[m][1] != 'np250']),
                  ('74 timsTOF', [m for m in antes if lab[m][1] != 'np250' and m in tims]),
                  ('np250', [m for m in antes if lab[m][1] == 'np250']),
                  ('607 completo', list(antes))]
        grupos += [(pn, [m for m in antes if lab[m][2] == pn])
                   for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext')]
        for pn, ms in grupos:
            if not ms:
                continue
            ds = [rr(despues[m], lab[m][0]) - rr(antes[m], lab[m][0]) for m in ms]
            gan = sum(1 for m in ms
                      if antes[m][:1] != despues[m][:1] and despues[m][:1] == [lab[m][0]])
            per = sum(1 for m in ms
                      if antes[m][:1] != despues[m][:1] and antes[m][:1] == [lab[m][0]])
            cab = sum(1 for m in ms if antes[m][:1] != despues[m][:1])
            bs = sorted(sum(ds[rnd.randrange(len(ds))] for _ in ds) / len(ds)
                        for _ in range(BOOT))
            nf, nt = sum(foras[m] for m in ms), sum(tot[m] for m in ms)
            print(f'  {pn:13s} n={len(ms):4d} | dMRR {sum(ds) / len(ds):+.5f} '
                  f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}] | '
                  f'cabezas {cab:3d} ({gan} ganadas, {per} perdidas) | '
                  f'forasteras {nf} de {nt} ({nf / max(nt, 1):.1%})')


if __name__ == '__main__':
    main()

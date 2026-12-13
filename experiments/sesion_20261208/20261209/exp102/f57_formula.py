"""EXP102 / F57, paso 0: ¿tienen las listas candidatas mas de una formula molecular?

Antes de correr msbuddy sobre nada hay que saber si hay algo que podar. Si todas las candidatas de
una molecula comparten formula, un prior de formula no puede cambiar ni un puesto, y la linea se
cierra sin gastar una hora de CPU. Si hay variedad de formulas, entonces si vale medir con que
frecuencia msbuddy acierta la formula de la verdad.

Se mide sobre las listas de A (arm1), que son las del 0,532.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

RDLogger.DisableLog('rdApp.*')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SUB = R / 'exp100/out/w_base/submission_arm1.csv'


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sp = pd.read_parquet(R / 'exp100/out/w_base/effective_query_spectra.parquet',
                         columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}
    d = pd.read_csv(SUB, dtype=str, keep_default_na=False)

    cache = {}

    def formula(smi):
        if smi not in cache:
            m = Chem.MolFromSmiles(smi)
            cache[smi] = CalcMolFormula(m) if m is not None else None
        return cache[smi]

    grupos = {'357 limpias': [], '74 timsTOF': [], 'np250': []}
    detalle = []
    for mid, s in d.iloc[:, :2].values:
        if mid not in lab:
            continue
        cands = [c for c in s.split(';') if c.strip()][:25]
        fs = [formula(c) for c in cands]
        fs_ok = [f for f in fs if f]
        n_f = len(set(fs_ok))
        verdad = lab[mid][0]
        # the truth's own formula, when the truth is in the list at all
        f_verdad = None
        for c, f in zip(cands, fs):
            if p7.mk(c) == verdad:
                f_verdad = f
                break
        mayoria = Counter(fs_ok).most_common(1)[0] if fs_ok else (None, 0)
        detalle.append((mid, len(cands), n_f, f_verdad, mayoria[0], mayoria[1]))
        if lab[mid][1] == 'np250':
            grupos['np250'].append(detalle[-1])
        else:
            grupos['357 limpias'].append(detalle[-1])
            if mid in tims:
                grupos['74 timsTOF'].append(detalle[-1])

    for nombre, filas in grupos.items():
        if not filas:
            continue
        n = len(filas)
        una = sum(1 for x in filas if x[2] <= 1)
        print(f'\n{nombre} (n={n})')
        print(f'  listas con UNA sola formula: {una} ({una / n:.1%})')
        print(f'  formulas distintas por lista: media {sum(x[2] for x in filas) / n:.2f} | '
              f'maximo {max(x[2] for x in filas)}')
        rep = Counter(x[2] for x in filas)
        print('  reparto: ' + ' | '.join(f'{k} formulas: {v}'
                                         for k, v in sorted(rep.items())[:8]))
        # when the truth IS in the list, does it share the majority formula?
        con = [x for x in filas if x[3]]
        if con:
            iguala = sum(1 for x in con if x[3] == x[4])
            print(f'  verdades presentes en la lista: {len(con)} | '
                  f'su formula coincide con la mayoritaria en {iguala} ({iguala / len(con):.1%})')
            # how many candidates would a perfect formula prior remove?
            pod = [(x[1] - x[5]) for x in con if x[3] == x[4]]
            if pod:
                print(f'  un prior de formula PERFECTO podaria, en esas, una media de '
                      f'{sum(pod) / len(pod):.1f} candidatas de {sum(x[1] for x in con) / len(con):.1f}')


def techo(lab, d, cache, tims):
    """Oracle ceiling: drop every candidate whose formula differs from the TRUTH's formula.

    No formula tool can beat this, msbuddy included, because this uses the answer. If the ceiling is
    small the line closes without running msbuddy at all. Molecules whose truth is not in the list
    score 0 either way, so they are kept in the denominator and never help.
    """
    def formula(smi):
        if smi not in cache:
            m = Chem.MolFromSmiles(smi)
            cache[smi] = CalcMolFormula(m) if m is not None else None
        return cache[smi]

    listas = {}
    for mid, s in d.iloc[:, :2].values:
        if mid in lab:
            listas[mid] = [c for c in s.split(';') if c.strip()][:25]

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    print('\n--- techo de un prior de formula PERFECTO (usa la respuesta) ---')
    for nombre, ms in (('357 limpias', [m for m in listas if lab[m][1] != 'np250']),
                       ('74 timsTOF', [m for m in listas
                                       if lab[m][1] != 'np250' and m in tims]),
                       ('np250', [m for m in listas if lab[m][1] == 'np250'])):
        antes = after = 0.
        movidas = 0
        for m in ms:
            t = lab[m][0]
            cands = listas[m]
            claves = [p7.mk(c) for c in cands]
            antes += rr(claves, t)
            f_t = None
            for c, k in zip(cands, claves):
                if k == t:
                    f_t = formula(c)
                    break
            if f_t is None:
                continue   # truth absent: 0 before and 0 after, nothing to filter
            filtradas = [k for c, k in zip(cands, claves) if formula(c) == f_t]
            after += rr(filtradas, t)
            if filtradas != claves:
                movidas += 1
        n = len(ms)
        print(f'  {nombre:13s} n={n:4d} | MRR {antes / n:.5f} -> {after / n:.5f} | '
              f'techo {+(after - antes) / n:+.5f} | listas filtradas {movidas}')


if __name__ == '__main__':
    main()
    _lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    _sp = pd.read_parquet(R / 'exp100/out/w_base/effective_query_spectra.parquet',
                          columns=['molecule_id', 'instrument_type'])
    _tims = {m for m, g in _sp.groupby('molecule_id')
             if any('tims' in str(x).lower() for x in g.instrument_type)}
    techo(_lab, pd.read_csv(SUB, dtype=str, keep_default_na=False), {}, _tims)

"""EXP102: por que neg_fuse dio exactamente 0, y la fusion rehecha.

Comprobado antes: las claves casan al 100 %, las 1150 candidatas tienen puntaje. Asi que el cero no
viene de claves que no casan. Queda el agrupamiento: neg_fuse agrupa por la lista `fz` de
vt_lists.json y se salta cualquier grupo con menos de 2 candidatas puntuadas. Esto imprime el tamano
real de los grupos y luego rehace la fusion con los grupos por FORMULA CALCULADA con RDKit, que es lo
que la fusion del pipeline quiere decir, mas una variante de un solo grupo por lista.
"""
import json
import math
import random
import sys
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
D = HERE / 'neg_v9'
W = R / 'exp100/out/w_base'
LAM = 0.5
MIN_COV = 2
BOOT = 4000


def z(vals):
    xs = [float(v) for v in vals if v is not None]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    if sd <= 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if v is not None else 0.0 for v in vals]


def load(p):
    raw = json.loads(p.read_text(encoding='utf-8'))
    return raw.get('scores') or raw


def rr(keys, t):
    return 1. / (keys.index(t) + 1) if t in keys else 0.


def main():
    ice, gl = load(D / 'ice_neg_out.json'), load(D / 'gl_neg_out.json')
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';')[:25] for m, s in sub.iloc[:, :2].values}

    fz = {}
    try:
        vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
        fz = {m: (d.get('fz') or []) for m, d in vt.items() if isinstance(d, dict)}
        tam = [len(v) for v in fz.values() if v]
        print(f'vt_lists: {len(vt)} entradas | con fz no vacio {len(tam)} | '
              f'largo medio de fz {sum(tam) / max(len(tam), 1):.1f}')
    except Exception as e:
        print('vt_lists no utilizable:', str(e)[:80])

    cache = {}

    def formula(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = CalcMolFormula(m) if m is not None else '?'
        return cache[s]

    for modo in ('fz de vt_lists', 'formula calculada', 'un solo grupo'):
        filas = []
        grupos_utiles = 0
        for m, v in lab.items():
            if m not in lists or v[1] == 'np250':
                continue
            sc = {**gl.get(m, {}), **ice.get(m, {})}
            if not sc:
                continue
            smis = lists[m]
            keys = [p7.mk(s) for s in smis]
            if modo == 'fz de vt_lists':
                f = fz.get(m) or []
                et = [f[i] if i < len(f) else '_' for i in range(len(smis))]
            elif modo == 'formula calculada':
                et = [formula(s) for s in smis]
            else:
                et = ['_'] * len(smis)
            g = {}
            for i, e in enumerate(et):
                g.setdefault(e, []).append(i)
            puesto = {i: float(i) for i in range(len(smis))}
            for _e, idx in g.items():
                vals = [sc.get(smis[i]) for i in idx]
                if sum(x is not None for x in vals) < MIN_COV:
                    continue
                grupos_utiles += 1
                zr = z([-float(i) for i in idx])
                zi = z(vals)
                nuevos = sorted(range(len(idx)), key=lambda j: -(zr[j] + LAM * zi[j]))
                # the group's own slots, reassigned in the new order
                for slot, j in zip(sorted(idx), [idx[o] for o in nuevos]):
                    puesto[j] = float(slot)
            nuevo = [k for _, k in sorted(zip([puesto[i] for i in range(len(keys))], keys))]
            filas.append((m, v[2], rr(keys, v[0]), rr(nuevo, v[0]),
                          keys[:1] == [v[0]], nuevo[:1] == [v[0]], keys != nuevo))
        if not filas:
            print(f'\n[{modo}] ninguna lista limpia con puntaje')
            continue
        n = len(filas)
        b = sum(x[2] for x in filas) / n
        a = sum(x[3] for x in filas) / n
        gan = sum(1 for x in filas if not x[4] and x[5])
        per = sum(1 for x in filas if x[4] and not x[5])
        mov = sum(1 for x in filas if x[6])
        ds = [x[3] - x[2] for x in filas]
        rnd = random.Random(20261213)
        bs = sorted(sum(ds[rnd.randrange(n)] for _ in range(n)) / n for _ in range(BOOT))
        print(f'\n[{modo}] limpias con puntaje {n} | grupos reordenables {grupos_utiles} | '
              f'listas que cambian {mov}')
        print(f'   MRR {b:.5f} -> {a:.5f} | delta {a - b:+.5f} '
              f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}] | '
              f'top-1 gana {gan} pierde {per}')
        por = {}
        for x in filas:
            por.setdefault(x[1], []).append(x)
        for pn, xs in sorted(por.items()):
            print(f'     {pn:8s} n={len(xs):3d} | '
                  f'{sum(y[2] for y in xs) / len(xs):.5f} -> '
                  f'{sum(y[3] for y in xs) / len(xs):.5f}')


if __name__ == '__main__':
    main()

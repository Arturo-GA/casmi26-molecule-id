"""EXP102 / B4: los controles que deciden si la fusion de negativos se envia.

Contexto que lo cambia todo: MassSpecGym 1.5 solo trae [M+H]+ y [M+Na]+, asi que los pesos NUNCA
vieron un espectro negativo y puntuarlos es extrapolacion. Con eso, el +0,04167 de las 12 limpias
necesita controles antes de gastar un cupo.

  1. np250, que son 34 de las 46 moleculas con puntaje: si ahi pierde una cabeza, no se envia.
  2. las 74 timsTOF limpias.
  3. control de permutacion: se barajan los puntajes DENTRO de cada lista. Si barajado gana lo mismo,
     el orden que aporta el simulador no lleva informacion.

Sobre el control 3, honestamente: lo que se pidio fue barajar los ESPECTROS entre moleculas de m/z
parecido y repetir la prediccion. Eso exige otra corrida del kernel, porque aqui ya solo tengo los
puntajes por candidata, y las candidatas son distintas en cada molecula. El control que si puedo
hacer con lo que hay es el de permutacion dentro de la lista, que responde a la misma pregunta por
otra via: si el valor del puntaje no importa, barajarlo no cambiara el resultado.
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
LAM, MIN_COV, BOOT, PERM = 0.5, 2, 4000, 400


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


_cache = {}


def formula(s):
    if s not in _cache:
        m = Chem.MolFromSmiles(s)
        _cache[s] = CalcMolFormula(m) if m is not None else '?'
    return _cache[s]


def fusionar(smis, sc, barajar=None):
    """Return the reordered metric keys. `barajar` is an RNG; if given, scores are permuted
    inside each formula group, keeping which candidates are covered."""
    keys = [p7.mk(s) for s in smis]
    g = {}
    for i, s in enumerate(smis):
        g.setdefault(formula(s), []).append(i)
    puesto = {i: float(i) for i in range(len(smis))}
    for _f, idx in g.items():
        vals = [sc.get(smis[i]) for i in idx]
        if sum(x is not None for x in vals) < MIN_COV:
            continue
        if barajar is not None:
            pres = [x is not None for x in vals]
            reales = [x for x in vals if x is not None]
            barajar.shuffle(reales)
            it = iter(reales)
            vals = [next(it) if p else None for p in pres]
        zr = z([-float(i) for i in idx])
        zi = z(vals)
        nuevos = sorted(range(len(idx)), key=lambda j: -(zr[j] + LAM * zi[j]))
        for slot, j in zip(sorted(idx), [idx[o] for o in nuevos]):
            puesto[j] = float(slot)
    return [k for _, k in sorted(zip([puesto[i] for i in range(len(keys))], keys))]


def main():
    ice, gl = load(D / 'ice_neg_out.json'), load(D / 'gl_neg_out.json')
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';')[:25] for m, s in sub.iloc[:, :2].values}
    sp = pd.read_parquet(W / 'effective_query_spectra.parquet',
                         columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}

    con = {m for m in (set(ice) | set(gl)) if m in lab and m in lists}
    print(f'moleculas con puntaje de negativos: {len(con)}')
    print(f'  limpias {sum(1 for m in con if lab[m][1] != "np250")} | '
          f'np250 {sum(1 for m in con if lab[m][1] == "np250")} | '
          f'timsTOF limpias {sum(1 for m in con if lab[m][1] != "np250" and m in tims)}')

    rnd = random.Random(20261213)
    POBL = [('12 limpias con puntaje', [m for m in con if lab[m][1] != 'np250']),
            ('np250 con puntaje', [m for m in con if lab[m][1] == 'np250']),
            ('timsTOF limpias con puntaje',
             [m for m in con if lab[m][1] != 'np250' and m in tims])]
    for nombre, ms in POBL:
        if not ms:
            print(f'\n[{nombre}] n=0, nada que medir')
            continue
        ds, gan, per = [], 0, 0
        for m in ms:
            sc = {**gl.get(m, {}), **ice.get(m, {})}
            base = [p7.mk(s) for s in lists[m]]
            nuevo = fusionar(lists[m], sc)
            ds.append(rr(nuevo, lab[m][0]) - rr(base, lab[m][0]))
            if base[:1] != nuevo[:1]:
                if nuevo[:1] == [lab[m][0]]:
                    gan += 1
                if base[:1] == [lab[m][0]]:
                    per += 1
        n = len(ms)
        bs = sorted(sum(ds[rnd.randrange(n)] for _ in range(n)) / n for _ in range(BOOT))
        print(f'\n[{nombre}] n={n}')
        print(f'  dMRR {sum(ds) / n:+.5f} [{bs[int(.025 * BOOT)]:+.5f}, '
              f'{bs[int(.975 * BOOT)]:+.5f}] | cabezas ganadas {gan} | perdidas {per}')
        # permutation control
        reales = sum(ds) / n
        prnd = random.Random(99)
        peores = []
        for _ in range(PERM):
            tot = 0.
            for m in ms:
                sc = {**gl.get(m, {}), **ice.get(m, {})}
                base = [p7.mk(s) for s in lists[m]]
                nuevo = fusionar(lists[m], sc, barajar=prnd)
                tot += rr(nuevo, lab[m][0]) - rr(base, lab[m][0])
            peores.append(tot / n)
        peores.sort()
        mejor_q = sum(1 for x in peores if x >= reales) / PERM
        print(f'  control de permutacion ({PERM} barajados): media {sum(peores) / PERM:+.5f} | '
              f'p95 {peores[int(.95 * PERM)]:+.5f} | '
              f'fraccion de barajados que igualan o superan al real {mejor_q:.3f}')


if __name__ == '__main__':
    main()

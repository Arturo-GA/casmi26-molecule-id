"""EXP102 / N66, censo: ¿forman las consultas una red util con el coseno modificado?

La idea que hay que probar o descartar: si dos consultas son vecinas espectrales, sus respuestas
deberian parecerse, y entonces se puede propagar informacion de una a otra. El censo mide cuanta red
hay ANTES de intentar propagar nada, en tres poblaciones:
  - las 357 limpias del panel (donde conocemos la respuesta y podemos comprobar si los vecinos
    comparten de verdad la estructura),
  - las 49 ciegas (sin cobertura de ICE/GL),
  - las 400 moleculas visibles del test, que son las que importan y donde NO conocemos la respuesta.

Coseno modificado: empareja picos que coinciden en m/z (tolerancia 0,02 Da) y ADEMAS picos cuya
diferencia de m/z iguala la diferencia de precursores, que es lo que capta analogos desplazados. Se
exige un minimo de picos compartidos para no contar coincidencias de uno o dos picos de ruido.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
TOL = 0.02
MIN_PICOS = 4
UMBRALES = (0.6, 0.7)


def espectros(p, cols=None):
    d = pd.read_parquet(p, columns=cols)
    out = {}
    for r in d.itertuples(index=False):
        mz = np.asarray(r.ms2_mzs, dtype=float)
        it = np.asarray(r.ms2_normalized_intensities, dtype=float)
        if mz.size == 0:
            continue
        it = np.sqrt(np.clip(it, 0, None))
        n = np.linalg.norm(it)
        if n == 0:
            continue
        orden = np.argsort(mz)
        out.setdefault(r.molecule_id, []).append(
            (mz[orden], (it / n)[orden], float(r.precursor_mz)))
    return out


def cos_mod(a, b):
    """Modified cosine with a greedy one-to-one matching, highest product first."""
    mza, ia, pa = a
    mzb, ib, pb = b
    dp = pa - pb
    pares = []
    for desp in ({0.0, dp} if abs(dp) > TOL else {0.0}):
        # for every peak of a, the peaks of b within tolerance of (mz_a - desp)
        idx = np.searchsorted(mzb, mza - desp - TOL)
        for i, j0 in enumerate(idx):
            j = j0
            objetivo = mza[i] - desp
            while j < mzb.size and mzb[j] <= objetivo + TOL:
                pares.append((ia[i] * ib[j], i, j))
                j += 1
    if not pares:
        return 0.0, 0
    pares.sort(reverse=True)
    usados_a, usados_b, s, n = set(), set(), 0.0, 0
    for v, i, j in pares:
        if i in usados_a or j in usados_b:
            continue
        usados_a.add(i)
        usados_b.add(j)
        s += v
        n += 1
    return s, n


def mejor(a, b):
    """Best score over every spectrum pair of the two molecules."""
    bs, bn = 0.0, 0
    for x in a:
        for y in b:
            s, n = cos_mod(x, y)
            if s > bs:
                bs, bn = s, n
    return bs, bn


def censo(nombre, ids, esp, verdad=None):
    ids = [m for m in ids if m in esp]
    print(f'\n{nombre} (n={len(ids)}, con espectro {len(ids)})')
    vec = {u: {m: [] for m in ids} for u in UMBRALES}
    for i, m in enumerate(ids):
        for n_ in ids[i + 1:]:
            s, k = mejor(esp[m], esp[n_])
            if k < MIN_PICOS:
                continue
            for u in UMBRALES:
                if s >= u:
                    vec[u][m].append((n_, s))
                    vec[u][n_].append((m, s))
    for u in UMBRALES:
        g = vec[u]
        con = [m for m in ids if g[m]]
        aristas = sum(len(g[m]) for m in ids) // 2
        print(f'  umbral {u}: {len(con)} de {len(ids)} con al menos un vecino '
              f'({len(con) / max(len(ids), 1):.1%}) | {aristas} aristas | '
              f'grado medio {2 * aristas / max(len(ids), 1):.2f}')
        if verdad:
            # does a neighbour actually share the answer? That is what propagation would need.
            mismo = tot = 0
            for m in con:
                for n_, _s in g[m]:
                    tot += 1
                    if verdad.get(m) and verdad[m] == verdad.get(n_):
                        mismo += 1
            if tot:
                print(f'     de {tot} pares vecinos, {mismo} comparten la respuesta exacta '
                      f'({mismo / tot:.1%})')
    return vec


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    cols = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']
    panel = espectros(R / 'exp100/out/w_base/effective_query_spectra.parquet', cols)
    print(f'panel: {len(panel)} moleculas con espectro')
    limpias = [m for m, v in lab.items() if v[1] != 'np250']
    verdad = {m: lab[m][0] for m in lab}
    censo('357 limpias', limpias, panel, verdad)

    test = espectros(R / 'exp92/np_input/comp/test.parquet', cols)
    print(f'\ntest visible: {len(test)} moleculas con espectro')
    censo('400 visibles del test', list(test), test)


if __name__ == '__main__':
    main()

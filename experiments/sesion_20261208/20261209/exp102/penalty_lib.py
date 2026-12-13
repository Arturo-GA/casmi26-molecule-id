"""EXP102: barrido del parametro de densidad (busqueda inversa) en el canal de biblioteca NO Enveda.

Idea: nuestras consultas traen 230 picos de mediana y las bibliotecas no Enveda unos 20
(picos_densidad.md). Una similitud simetrica cuenta como desacuerdo los ~210 picos de la consulta sin
pareja, que solo reflejan que la referencia se midio con menos sensibilidad. La correccion es un
unico parametro:

    sum_qry = sum_matched_qry + (sum_total_qry - sum_matched_qry) * (1 - penalty)

penalty=0 es la similitud simetrica de siempre; penalty=1 ignora del todo los picos de la consulta
sin pareja (busqueda inversa de Xing y Dorrestein 2025).

AVISO DE ALCANCE, que hay que leer antes que los numeros: esto NO parchea el canal de biblioteca de
A. En el notebook la similitud se calcula aguas arriba, dentro del codigo empaquetado, y lo unico que
llega al cuaderno es library_max, un escalar por candidata: ni los picos emparejados ni la referencia
ganadora se conservan. Asi que aqui el canal se REIMPLEMENTA desde los espectros, y por eso
**penalty=0 no reproduce A al candidato**; no puede. El control que si se puede hacer, y se hace, es
comparar mi similitud con el library_max de A y ver si coinciden donde los dos existen.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = R / 'exp100/out/w_base'
TRAIN = R / 'exp92/np_input/comp/train.parquet'
TOL = 0.01          # Da
ENVEDA = ('enveda-180', 'enveda-np-examples')
PEN = (0.0, 0.3, 0.6, 1.0)


def sim(qm, qi, rm, ri, penalty):
    """Similitud tipo coseno con la normalizacion de la consulta ajustada por `penalty`."""
    if not qm or not rm:
        return 0.0, 0
    num = 0.0
    mq = 0.0
    i = j = 0
    n = 0
    while i < len(qm) and j < len(rm):
        d = qm[i] - rm[j]
        if d < -TOL:
            i += 1
        elif d > TOL:
            j += 1
        else:
            num += math.sqrt(max(qi[i], 0.0) * max(ri[j], 0.0))
            mq += qi[i]
            n += 1
            i += 1
            j += 1
    tq = sum(qi)
    sq = mq + (tq - mq) * (1.0 - penalty)
    sr = sum(ri)
    if sq <= 0 or sr <= 0:
        return 0.0, n
    return num / math.sqrt(sq * sr), n


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    import pandas as pd
    sub = pd.read_csv(W / 'submission_arm1.csv', dtype=str, keep_default_na=False)
    listas = {m: s.split(';')[:25] for m, s in sub.iloc[:, :2].values}
    listas = {m: v for m, v in listas.items() if m in lab}
    # ik14 de cada candidata
    k_de = {}
    quiero = set()
    for m, smis in listas.items():
        for s in smis:
            k = p7.mk(s)
            k_de[(m, s)] = k
            quiero.add(k)
    print(f'moleculas {len(listas)} | claves de candidata distintas {len(quiero)}')

    # espectros de consulta
    qt = pq.read_table(W / 'effective_query_spectra.parquet',
                       columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities',
                                'instrument_type'])
    Q = defaultdict(list)
    for mid, mz, it in zip(qt.column('molecule_id').to_pylist(),
                           qt.column('ms2_mzs').to_pylist(),
                           qt.column('ms2_normalized_intensities').to_pylist()):
        if mid in listas and mz:
            z = sorted(zip(mz, it))
            Q[mid].append(([a for a, _ in z], [b for _, b in z]))
    tims = {m for m, g in zip(qt.column('molecule_id').to_pylist(),
                              qt.column('instrument_type').to_pylist())
            if 'tims' in str(g).lower()}
    print(f'consultas con espectro: {len(Q)} | timsTOF {len(tims & set(listas))}')

    # referencias no Enveda de esas claves, en lotes para no cargar 3,8 GB
    REF = defaultdict(list)
    f = pq.ParquetFile(TRAIN)
    leidas = 0
    for b in f.iter_batches(batch_size=200_000,
                            columns=['ingest_lib', 'inchikey14', 'ms2_mzs',
                                     'ms2_normalized_intensities']):
        lib = b.column('ingest_lib').to_pylist()
        k14 = b.column('inchikey14').to_pylist()
        leidas += len(k14)
        idx = [i for i, (L, K) in enumerate(zip(lib, k14))
               if K in quiero and L not in ENVEDA]
        if not idx:
            continue
        mz = b.column('ms2_mzs').to_pylist()
        it = b.column('ms2_normalized_intensities').to_pylist()
        for i in idx:
            if mz[i]:
                z = sorted(zip(mz[i], it[i]))
                REF[k14[i]].append((lib[i], [a for a, _ in z], [c for _, c in z]))
    print(f'filas de train leidas {leidas} | claves con referencia no Enveda {len(REF)} | '
          f'espectros de referencia {sum(len(v) for v in REF.values())}')
    if not REF:
        print('sin referencias: nada que barrer')
        return

    POB = {'357 limpias': [m for m in listas if lab[m][1] != 'np250'],
           '74 timsTOF limpias': [m for m in listas
                                  if lab[m][1] != 'np250' and m in tims],
           'np250': [m for m in listas if lab[m][1] == 'np250']}

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    # similitud por (molecula, candidata) para cada penalty
    S = {p: {} for p in PEN}
    MIN_PICOS = 4
    cubiertas = 0
    for m, smis in listas.items():
        qs = Q.get(m) or []
        if not qs:
            continue
        for s in smis:
            refs = REF.get(k_de[(m, s)])
            if not refs:
                continue
            cubiertas += 1
            for p in PEN:
                mejor = 0.0
                for _lib, rm, ri in refs:
                    for qm, qi in qs:
                        v, n = sim(qm, qi, rm, ri, p)
                        if n >= MIN_PICOS and v > mejor:
                            mejor = v
                S[p][(m, s)] = mejor
    print(f'pares (molecula, candidata) con referencia: {cubiertas}')

    # control: comparar penalty=0 con el library_max de A
    ev = pq.read_table(W / 'frozen_candidate_evidence.parquet',
                       columns=['molecule_id', 'smiles', 'library_max']).to_pydict()
    lm = {(a, b): c for a, b, c in zip(ev['molecule_id'], ev['smiles'], ev['library_max'])}
    pares = [(S[0.0][k], lm[k]) for k in S[0.0] if k in lm and lm[k] is not None]
    if pares:
        n = len(pares)
        mx = sum(a for a, _ in pares) / n
        my = sum(b for _, b in pares) / n
        vx = sum((a - mx) ** 2 for a, _ in pares)
        vy = sum((b - my) ** 2 for _, b in pares)
        cv = sum((a - mx) * (b - my) for a, b in pares)
        r = cv / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float('nan')
        print(f'\ncontrol contra library_max de A: n={n} | mi media {mx:.4f} | '
              f'su media {my:.4f} | correlacion r={r:.4f}')
        print('  (no se espera igualdad: es una reimplementacion, no el canal de A)')

    print(f'\n{"poblacion":22s} {"penalty":>8s} {"MRR":>9s} {"d vs A":>9s} '
          f'{"cab":>5s} {"gana":>5s} {"pierde":>7s} {"reord":>6s}')
    import random
    rnd = random.Random(20261213)
    for nom, ms in POB.items():
        base = {m: [p7.mk(x) for x in listas[m]] for m in ms}
        mrr0 = sum(rr(base[m], lab[m][0]) for m in ms) / len(ms)
        print(f'{nom:22s} {"A":>8s} {mrr0:9.5f} {"-":>9s} {"-":>5s} {"-":>5s} '
              f'{"-":>7s} {"-":>6s}')
        for p in PEN:
            ds, gan, per, cab, reo = [], 0, 0, 0, 0
            for m in ms:
                sc = [S[p].get((m, s)) for s in listas[m]]
                if sum(1 for x in sc if x) < 1:
                    ds.append(0.0)
                    continue
                reo += 1
                orden = sorted(range(len(listas[m])),
                               key=lambda i: (-(sc[i] or -1e9), i))
                nuevo = [base[m][i] for i in orden]
                ds.append(rr(nuevo, lab[m][0]) - rr(base[m], lab[m][0]))
                if nuevo[:1] != base[m][:1]:
                    cab += 1
                    if nuevo[:1] == [lab[m][0]]:
                        gan += 1
                    if base[m][:1] == [lab[m][0]]:
                        per += 1
            d = sum(ds) / len(ds)
            bs = sorted(sum(ds[rnd.randrange(len(ds))] for _ in ds) / len(ds)
                        for _ in range(2000))
            print(f'{"":22s} {p:8.1f} {mrr0 + d:9.5f} {d:+9.5f} {cab:5d} {gan:5d} '
                  f'{per:7d} {reo:6d}   IC [{bs[50]:+.5f}, {bs[1949]:+.5f}]')


if __name__ == '__main__':
    main()

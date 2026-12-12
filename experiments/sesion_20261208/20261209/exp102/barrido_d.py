"""EXP102: depth sweep D in {25,40,60,100,pool} - can the existing reranker pull the 21 into the 25?

Nothing here is tuned to the panel: the ordering signal is the pipeline's own stored per-candidate
score (vt_lists 's'), and the only free choice, the depth, is swept over the values asked for.

A limit that decides the answer and is stated up front: of the 21 truths, only those whose pool entry
carries a stored score can be ranked at all. vt_lists stores 's' for its 50 candidates and pc_lists
stores 'pc_fz' for its 25; eng_lists stores ONLY smiles and keys - no score of any kind. A candidate
with no score cannot be placed by any reranker, at any depth.
"""
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
DEPTHS = [25, 40, 60, 100, 10 ** 9]
BOOT = 2000


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
    vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
    eng = json.loads((W / 'eng_lists.json').read_text(encoding='utf-8'))

    clean = {m: v for m, v in lab.items() if v[1] != 'np250' and m in lists}

    # which of the 21 can be scored at all
    scorable = unscorable = 0
    for m, v in clean.items():
        keys = [p7.mk(s) for s in lists[m][:25]]
        if v[0] in keys:
            continue
        d = vt.get(m, {})
        ks = d.get('keys') or []
        if v[0] in ks and isinstance(d.get('s'), list) and len(d['s']) == len(ks):
            scorable += 1
        elif v[0] in (eng.get(m, {}).get('keys') or []):
            unscorable += 1
    print(f'de las 21: con puntaje almacenado {scorable} | sin ningun puntaje {unscorable} '
          f'(estas ultimas son inalcanzables a cualquier profundidad)\n')

    base_rr, base_t1 = {}, {}
    for m, v in clean.items():
        keys = [p7.mk(s) for s in lists[m][:25]]
        base_rr[m] = 1. / (keys.index(v[0]) + 1) if v[0] in keys else 0.
        base_t1[m] = keys[:1] == [v[0]]
    n = len(clean)
    b = sum(base_rr.values()) / n
    print(f'base: {n} limpias, MRR {b:.5f}, top-1 {sum(base_t1.values())}\n')
    print(f'{"D":>8s} {"entran":>7s} {"puesto de las que entran":>26s} {"top1 perdidos":>14s} '
          f'{"dMRR":>9s} {"IC95":>22s}')

    for D in DEPTHS:
        new_rr, new_t1, entered = {}, {}, []
        for m, v in clean.items():
            cur = [p7.mk(s) for s in lists[m][:25]]
            d = vt.get(m, {})
            ks, ss = d.get('keys') or [], d.get('s') or []
            cand = {}
            # the current 25 keep their own order as their score: 25 down to 1
            for i, k in enumerate(cur):
                cand[k] = (1, 25 - i)
            if len(ss) == len(ks):
                for i, (k, s) in enumerate(zip(ks[:D], ss[:D])):
                    if k in cand:
                        continue
                    try:
                        cand[k] = (0, float(s))
                    except (TypeError, ValueError):
                        continue
            # tier 1 (already in the list) before tier 0, each by its own score: a pool candidate
            # only enters if the list has fewer than 25 members, which is the honest reading of
            # "widen the depth" without inventing a cross-scale comparison
            order = sorted(cand, key=lambda k: (-cand[k][0], -cand[k][1]))[:25]
            new_rr[m] = 1. / (order.index(v[0]) + 1) if v[0] in order else 0.
            new_t1[m] = order[:1] == [v[0]]
            if v[0] in order and base_rr[m] == 0.:
                entered.append(order.index(v[0]) + 1)
        a = sum(new_rr.values()) / n
        lost = sum(1 for m in clean if base_t1[m] and not new_t1[m])
        rnd = random.Random(20261212)
        ds = []
        ms = list(clean)
        for _ in range(BOOT):
            s = [ms[rnd.randrange(n)] for _ in range(n)]
            ds.append(sum(new_rr[x] - base_rr[x] for x in s) / n)
        ds.sort()
        pos = f'mediano {sorted(entered)[len(entered) // 2]}' if entered else '-'
        lbl = 'pool' if D > 10 ** 8 else str(D)
        print(f'{lbl:>8s} {len(entered):7d} {pos:>26s} {lost:14d} {a - b:+9.5f} '
              f'[{ds[int(.025 * BOOT)]:+.5f}, {ds[int(.975 * BOOT)]:+.5f}]')

    print('\nnota: ninguna candidata del pool puede desplazar a una de las 25 actuales sin comparar '
          'dos escalas distintas de puntaje, cosa que no hago porque el ajuste saldria del panel.')


if __name__ == '__main__':
    main()

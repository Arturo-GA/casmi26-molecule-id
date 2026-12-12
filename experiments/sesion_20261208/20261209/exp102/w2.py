"""EXP102 W-2: where the truth actually sits, and what each possible move is worth at most.

With every cheap idea closed, this is the diagnostic that says where the remaining score lives. For the
607 panel molecules it reports the rank the truth holds (or that it is absent), per group, and then turns
that into the only numbers that matter for the last 48 hours: the MRR gain available from winning each
rank band, if a move were PERFECT on it.

  moving a truth from rank r to rank 1 is worth (1 - 1/r)/607
  so the whole of rank 2 is worth 0.5/607 per molecule, rank 3 0.67/607, and so on.

That makes the cost of being wrong explicit too: any reorder that touches rank 1 risks the 1/607 each
already-correct head is worth, and we hold 326-ish of those.
"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'


def main():
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: [t for t in s.split(';') if t][:25] for m, s in sub.iloc[:, :2].values if m in p7.LAB}
    n = len(lists)
    rank, bygroup = {}, {}
    for m, L in lists.items():
        K = [p7.mk(s) for s in L]
        tr = p7.LAB[m][0]
        r = K.index(tr) + 1 if tr in K else 0
        rank[m] = r
        bygroup.setdefault(p7.LAB[m][1], Counter())[r] += 1
    c = Counter(rank.values())
    mrr = sum(1.0 / r for r in rank.values() if r) / n
    print(f'panel {n} | MRR@25 {mrr:.5f} | rank 1 {c[1]} | in list {n - c[0]} | absent {c[0]}')

    print('\nrank of the truth, and what winning that whole rank would be worth')
    cum = 0.0
    for r in range(2, 26):
        if not c[r]:
            continue
        gain = c[r] * (1 - 1.0 / r) / n
        cum += gain
        print(f'  rank {r:2d}: {c[r]:3d} molecules   perfect promotion to rank 1 = +{gain:.5f}   '
              f'(running total +{cum:.5f})')
    print(f'  absent from the list entirely: {c[0]} molecules   '
          f'perfect recovery at rank 1 = +{c[0] / n:.5f}')
    print(f'\n  every already-correct head is worth 1/{n} = {1.0/n:.5f}; we hold {c[1]} of them, '
          f'so a reorder that breaks 3 of them costs {3.0/n:.5f}')

    print('\nby group (rank 1 / in list / absent / MRR)')
    for g, cc in sorted(bygroup.items()):
        tot = sum(cc.values())
        gm = sum(k / r for r, k in cc.items() if r) / tot
        print(f'  {g:>6}: {tot:3d} molecules | rank1 {cc[1]:3d} | in list {tot - cc[0]:3d} | '
              f'absent {cc[0]:3d} | MRR {gm:.5f}')

    print('\nthe two bands worth naming:')
    b25 = sum(c[r] for r in range(2, 6))
    g25 = sum(c[r] * (1 - 1.0 / r) for r in range(2, 6)) / n
    b625 = sum(c[r] for r in range(6, 26))
    g625 = sum(c[r] * (1 - 1.0 / r) for r in range(6, 26)) / n
    print(f'  ranks 2-5:  {b25} molecules, perfect = +{g25:.5f}')
    print(f'  ranks 6-25: {b625} molecules, perfect = +{g625:.5f}')


if __name__ == '__main__':
    main()

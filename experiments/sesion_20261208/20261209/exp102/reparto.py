"""EXP102: where the truth sits in A's replay, restricted to the 357 clean, with each block's MRR ceiling.

The ceiling is what the block would contribute if every truth in it were lifted to rank 1: its share of
the panel. That is the honest upper bound on any reranker that only reorders.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    clean = {m: v for m, v in lab.items() if v[1] != 'np250'}
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}

    blocks = {'1': 0, '2': 0, '3-5': 0, '6-25': 0, 'fuera': 0}
    rr = 0.
    n = 0
    per_panel = {}
    for m, v in clean.items():
        if m not in lists:
            continue
        n += 1
        keys = [p7.mk(s) for s in lists[m][:25]]
        tk = v[0]
        r = keys.index(tk) + 1 if tk in keys else None
        b = ('1' if r == 1 else '2' if r == 2 else '3-5' if r and r <= 5
             else '6-25' if r else 'fuera')
        blocks[b] += 1
        rr += 1. / r if r else 0.
        p = v[2]
        per_panel.setdefault(p, {'n': 0, 'rr': 0., 'top1': 0})
        per_panel[p]['n'] += 1
        per_panel[p]['rr'] += 1. / r if r else 0.
        per_panel[p]['top1'] += r == 1

    print(f'limpias evaluadas: {n} | MRR@25 actual {rr / n:.5f}\n')
    print(f'{"bloque":8s} {"n":>4s} {"% ":>6s} {"MRR que aporta hoy":>20s} {"techo si todas a 1":>20s}')
    contrib = {'1': 1., '2': .5, '3-5': None, '6-25': None, 'fuera': 0.}
    for b, c in blocks.items():
        if b == '1':
            now = c / n
        elif b == '2':
            now = c * .5 / n
        elif b == 'fuera':
            now = 0.
        else:
            now = None
        ceil = c / n          # every truth of the block at rank 1
        now_s = f'{now:.5f}' if now is not None else '(ver abajo)'
        print(f'{b:8s} {c:4d} {100 * c / n:5.1f}% {now_s:>20s} {ceil:20.5f}')

    # exact current contribution of the 3-5 and 6-25 blocks
    for lo, hi, tag in ((3, 5, '3-5'), (6, 25, '6-25')):
        s = 0.
        for m, v in clean.items():
            if m not in lists:
                continue
            keys = [p7.mk(x) for x in lists[m][:25]]
            if v[0] in keys:
                r = keys.index(v[0]) + 1
                if lo <= r <= hi:
                    s += 1. / r
        print(f'  bloque {tag}: aporta hoy {s / n:.5f} | ganancia maxima si subieran a 1: '
              f'{(blocks[tag] - s * n / 1) / n if False else blocks[tag] / n - s / n:.5f}')

    print('\npor panel (como se pidio reportar desde ahora):')
    for p, d in sorted(per_panel.items()):
        print(f'  {p:9s} n={d["n"]:3d} | MRR {d["rr"] / d["n"]:.5f} | top-1 {d["top1"]}/{d["n"]}')


if __name__ == '__main__':
    main()

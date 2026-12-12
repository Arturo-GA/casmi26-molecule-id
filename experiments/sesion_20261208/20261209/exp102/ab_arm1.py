"""EXP102: B against A on the arm1 replays - the comparison that matches what was submitted.

The earlier A/B table used w_base/submission.csv and w_nostrat/submission.csv, the pipelines' final
outputs. Both runs also saved an "arm1" arm (their layers_log says {"arm1": "ok", "tail_only": "ok"}),
and A arm1 is the one whose figures match the submitted 0.532 notebook. So the honest pairing is
arm1 against arm1.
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

PAIRS = [
    ('A arm1 -> B arm1', R / 'exp100/out/w_base/submission_arm1.csv',
     R / 'exp100/out/w_nostrat/submission_arm1.csv'),
    ('A arm1 -> C', R / 'exp100/out/w_base/submission_arm1.csv',
     R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv'),
    ('B arm1 -> C', R / 'exp100/out/w_nostrat/submission_arm1.csv',
     R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv'),
]
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    rnd = random.Random(20261212)

    def rr(k, t):
        return 1. / (k.index(t) + 1) if t in k else 0.

    for nm, pa, pb in PAIRS:
        A, B = lists_of(pa), lists_of(pb)
        print(f'\n### {nm} ###')
        for grp, pick in (('limpias', lambda v: v[1] != 'np250'),
                          ('np250', lambda v: v[1] == 'np250'),
                          ('ciead', lambda v: v[2] == 'ciead'),
                          ('rypar', lambda v: v[2] == 'rypar'),
                          ('myco', lambda v: v[2] == 'myco'),
                          ('mfsa', lambda v: v[2] == 'mfsa'),
                          ('mycoext', lambda v: v[2] == 'mycoext')):
            ms = [m for m, v in lab.items() if pick(v) and m in A and m in B]
            if not ms:
                continue
            d = [rr(B[m], lab[m][0]) - rr(A[m], lab[m][0]) for m in ms]
            div = [m for m in ms if A[m][:1] != B[m][:1]]
            w = sum(1 for m in div if B[m][:1] == [lab[m][0]])
            l = sum(1 for m in div if A[m][:1] == [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'  {grp:9s} n={len(ms):4d} | MRR {sum(rr(A[m], lab[m][0]) for m in ms) / len(ms):.5f}'
                  f' -> {sum(rr(B[m], lab[m][0]) for m in ms) / len(ms):.5f}'
                  f' | dMRR {sum(d) / len(d):+.5f} [{bs[int(.025 * BOOT)]:+.5f}, '
                  f'{bs[int(.975 * BOOT)]:+.5f}] | cabezas distintas {len(div)}'
                  f' gana {w} pierde {l} ninguna {len(div) - w - l}')


if __name__ == '__main__':
    main()

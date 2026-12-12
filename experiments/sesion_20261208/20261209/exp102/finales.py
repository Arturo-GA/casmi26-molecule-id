"""EXP102: what the panel can and cannot say about the two finals Arturo marks on the 14th.

Candidates with a public score worth considering:
  59637501  0.532  FRNet + tail                      -> replay w_base/submission_arm1.csv
  59637508  0.532  tail only, no head change         -> replay w_base/submission_tail_only.csv
  59724575  0.531  VT on every molecule (V-all)      -> NO panel replay on this machine
  59681180  0.529  no STRAT                          -> replay w_nostrat/submission_arm1.csv

The V-all line was run as a test-only kernel, so there is no 607-row replay for it and the panel
cannot rank it. What the panel CAN do is measure the VT layer itself, by comparing the arm1 arms of
the runs with and without VT, which says whether widening VT is likely to help or hurt in private.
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

F = {
    'A 59637501 (arm1)': R / 'exp100/out/w_base/submission_arm1.csv',
    'B 59681180 (sin STRAT)': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'sin VT (w_novt arm1)': R / 'exp100/out/w_novt/submission_arm1.csv',
}
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in F.items() if p.exists()}
    rnd = random.Random(20261212)

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    print('MRR@25 de los tres replays disponibles')
    for grp, pick in (('607 completo', lambda v: True),
                      ('357 limpias', lambda v: v[1] != 'np250'),
                      ('np250', lambda v: v[1] == 'np250')):
        ms = [m for m, v in lab.items() if pick(v) and all(m in x for x in L.values())]
        print(f'  {grp:13s} n={len(ms):4d} | ' + ' | '.join(
            f'{k} {sum(rr(L[k][m], lab[m][0]) for m in ms) / len(ms):.5f}' for k in L))

    base = 'A 59637501 (arm1)'
    for other in [k for k in L if k != base]:
        print(f'\n{other} frente a {base}')
        for grp, pick in (('607 completo', lambda v: True),
                          ('357 limpias', lambda v: v[1] != 'np250'),
                          ('np250', lambda v: v[1] == 'np250')):
            ms = [m for m, v in lab.items() if pick(v) and all(m in x for x in L.values())]
            d = [rr(L[other][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
            div = [m for m in ms if L[base][m][:1] != L[other][m][:1]]
            w = sum(1 for m in div if L[other][m][:1] == [lab[m][0]])
            l = sum(1 for m in div if L[base][m][:1] == [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'  {grp:13s} delta {sum(d) / len(d):+.5f} '
                  f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}] | '
                  f'cabezas {len(div)} ({w} a favor, {l} en contra)')


if __name__ == '__main__':
    main()

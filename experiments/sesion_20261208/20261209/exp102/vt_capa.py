"""EXP102: the VT layer, measured where the competition actually lives.

What "sin VT" is, exactly (read from exp100/build_novt.py, not guessed): run100.ipynb with ONE cell
inserted right after the "VT x ANALOG AGREEMENT" cell (code cell 34) that copies
submission_before_vt.csv back over submission.csv. That undoes the virtual NP tier's MERGE while
leaving its side files (vt_lists.json, analog_cands.json) in place, so every later stage - overlay,
e160, C2, Iter17, the layers - still runs and still sees them. Its own docstring records that the VT
step cost -0.030 MRR on the 294 and -0.012 on the 250 NP at first order, and that e160 recovers part
of it, which is why only a replay settles the net effect.

Replays used:
  arm1          exp100/out/w_base/submission_arm1.csv      STRAT on,  VT on
  B (sin STRAT) exp100/out/w_nostrat/submission_arm1.csv   STRAT off, VT on
  sin VT        exp100/out/w_novt/submission_arm1.csv      STRAT on,  VT merge undone

NOT measurable here: "sin STRAT + sin VT". There is no such replay, and it cannot be built from what
is on disk. exp100/out/w_nostrat/submission_before_vt.csv is NOT that arm - it is an earlier point of
the pipeline, before overlay/e160/C2/Iter17 ran at all, so it answers a different question. It is
measured below anyway, clearly labelled, because it bounds nothing but shows where B stood pre-VT.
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

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SPEC = R / 'exp100/out/w_base/effective_query_spectra.parquet'
F = {
    'arm1': R / 'exp100/out/w_base/submission_arm1.csv',
    'B': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'novt': R / 'exp100/out/w_novt/submission_arm1.csv',
    'B pre-VT (otra cosa)': R / 'exp100/out/w_nostrat/submission_before_vt.csv',
}
PAIRS = [('arm1', 'novt'), ('arm1', 'B'), ('B', 'novt'), ('B', 'B pre-VT (otra cosa)')]
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sp = pd.read_parquet(SPEC, columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}
    L = {k: lists_of(p) for k, p in F.items() if p.exists()}
    rnd = random.Random(20261212)

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    GRUPOS = (
        ('357 limpias', lambda m, v: v[1] != 'np250'),
        ('timsTOF (74)', lambda m, v: v[1] != 'np250' and m in tims),
        ('no timsTOF (283)', lambda m, v: v[1] != 'np250' and m not in tims),
        ('np250', lambda m, v: v[1] == 'np250'),
        ('607 completo', lambda m, v: True),
    )

    print('MRR@25 absoluto')
    for g, pick in GRUPOS:
        ms = [m for m, v in lab.items() if pick(m, v) and all(m in x for x in L.values())]
        print(f'  {g:17s} n={len(ms):4d} | ' + ' | '.join(
            f'{k} {sum(rr(L[k][m], lab[m][0]) for m in ms) / len(ms):.5f}' for k in L))

    for base, top in PAIRS:
        if base not in L or top not in L:
            continue
        print(f'\n{top} frente a {base}')
        for g, pick in GRUPOS:
            ms = [m for m, v in lab.items() if pick(m, v) and all(m in x for x in L.values())]
            d = [rr(L[top][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
            div = [m for m in ms if L[base][m][:1] != L[top][m][:1]]
            w = sum(1 for m in div if L[top][m][:1] == [lab[m][0]])
            l = sum(1 for m in div if L[base][m][:1] == [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'  {g:17s} n={len(ms):4d} | delta {sum(d) / len(d):+.5f} '
                  f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}] | '
                  f'cabezas {len(div)} ({w} a favor, {l} en contra)')


if __name__ == '__main__':
    main()

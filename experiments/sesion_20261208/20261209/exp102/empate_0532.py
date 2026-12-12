"""EXP102: the two submissions tied at 0.532 - which one should be the first final?

The refreshed ledger shows 59637501 ("FRNet protegido + cola Exp19") and 59637508 ("cola Exp19, sin
cambios de cabeza") both at public 0.532. The public score reads 400 molecules; the private one will
read the rest, so a tie in public is not a tie in expectation. The w_base run saved exactly these two
arms - its layers_log is {"arm1": "ok", "tail_only": "ok"} - so both are measurable on the panel.

Mapping claimed and checked below: arm1 = FRNet head + tail, tail_only = tail with no head change.
If tail_only leaves every rank 1 identical to the pre-FRNet file, the mapping is confirmed.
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
    'arm1 (FRNet + cola)': R / 'exp100/out/w_base/submission_arm1.csv',
    'tail_only (sin cabeza)': R / 'exp100/out/w_base/submission_tail_only.csv',
    'pre_neon17': R / 'exp100/out/w_base/submission_pre_neon17.csv',
}
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in F.items() if p.exists()}
    for k, p in F.items():
        print(f'{k:24s} {"existe" if p.exists() else "NO EXISTE"}')
    rnd = random.Random(20261212)

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    a, b = 'arm1 (FRNet + cola)', 'tail_only (sin cabeza)'
    if 'pre_neon17' in L:
        n = sum(1 for m in L[b] if m in L['pre_neon17']
                and L[b][m][:1] != L['pre_neon17'][m][:1])
        print(f'\ncomprobacion del mapeo: tail_only cambia {n} cabezas frente a pre_neon17 '
              f'({"0 = coherente con «sin cambios de cabeza»" if n == 0 else "NO encaja"})')
        n2 = sum(1 for m in L[a] if m in L['pre_neon17']
                 and L[a][m][:1] != L['pre_neon17'][m][:1])
        print(f'                     arm1 cambia {n2} cabezas frente a pre_neon17')

    print('\nMRR@25 de los dos empatados en 0,532 publico')
    for grp, pick in (('limpias', lambda v: v[1] != 'np250'),
                      ('np250', lambda v: v[1] == 'np250'),
                      ('607 completo', lambda v: True),
                      ('ciead', lambda v: v[2] == 'ciead'),
                      ('rypar', lambda v: v[2] == 'rypar'),
                      ('myco', lambda v: v[2] == 'myco'),
                      ('mfsa', lambda v: v[2] == 'mfsa'),
                      ('mycoext', lambda v: v[2] == 'mycoext')):
        ms = [m for m, v in lab.items() if pick(v) and m in L[a] and m in L[b]]
        if not ms:
            continue
        d = [rr(L[b][m], lab[m][0]) - rr(L[a][m], lab[m][0]) for m in ms]
        div = [m for m in ms if L[a][m][:1] != L[b][m][:1]]
        w = sum(1 for m in div if L[b][m][:1] == [lab[m][0]])
        l = sum(1 for m in div if L[a][m][:1] == [lab[m][0]])
        bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
        print(f'  {grp:13s} n={len(ms):4d} | arm1 {sum(rr(L[a][m], lab[m][0]) for m in ms) / len(ms):.5f}'
              f' | tail_only {sum(rr(L[b][m], lab[m][0]) for m in ms) / len(ms):.5f}'
              f' | delta {sum(d) / len(d):+.5f} [{bs[int(.025 * BOOT)]:+.5f}, '
              f'{bs[int(.975 * BOOT)]:+.5f}] | cabezas {len(div)} ({w} a tail_only, {l} a arm1)')


if __name__ == '__main__':
    main()

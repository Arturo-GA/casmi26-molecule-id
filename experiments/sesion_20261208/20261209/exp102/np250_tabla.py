"""EXP102: MRR en np250 de cada candidata con publico conocido, contra A, con IC pareado.

Sirve para contrastar una afirmacion externa: que np250 (enveda-np-examples) es el unico split que
predice el orden del publico. Los publicos que tenemos: A 0,532 | tail_only 0,532 | B 0,529 |
sin VT 0,483.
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
BOOT = 4000
F = {
    'A 59637501 (0,532)': R / 'exp100/out/w_base/submission_arm1.csv',
    'tail_only 59637508 (0,532)': R / 'exp100/out/w_base/submission_tail_only.csv',
    'B 59681180 (0,529)': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'sin VT ~59704742 (0,483)': R / 'exp100/out/w_novt/submission_arm1.csv',
    'C 59780274 (sin puntaje)': R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv',
}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    np250 = [m for m, v in lab.items() if v[1] == 'np250']
    L = {}
    for k, p in F.items():
        if not p.is_file():
            print(f'{k}: NO existe {p.name}')
            continue
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        L[k] = {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    base = 'A 59637501 (0,532)'
    rnd = random.Random(20261213)
    print(f'np250: n={len(np250)}\n')
    print(f'{"candidata":28s} {"MRR np250":>10s} {"d vs A":>9s} {"IC 95 % pareado":>26s} '
          f'{"cab":>5s} {"gana":>5s} {"pierde":>7s}')
    for k, X in L.items():
        ms = [m for m in np250 if m in X and m in L[base]]
        mrr = sum(rr(X[m], lab[m][0]) for m in ms) / len(ms)
        ds = [rr(X[m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
        cab = sum(1 for m in ms if X[m][:1] != L[base][m][:1])
        gan = sum(1 for m in ms if X[m][:1] != L[base][m][:1] and X[m][:1] == [lab[m][0]])
        per = sum(1 for m in ms if X[m][:1] != L[base][m][:1] and L[base][m][:1] == [lab[m][0]])
        if k == base:
            print(f'{k:28s} {mrr:10.5f} {"-":>9s} {"-":>26s} {"-":>5s} {"-":>5s} {"-":>7s}')
            continue
        bs = sorted(sum(ds[rnd.randrange(len(ds))] for _ in ds) / len(ds) for _ in range(BOOT))
        ic = f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}]'
        print(f'{k:28s} {mrr:10.5f} {sum(ds) / len(ds):+9.5f} {ic:>26s} '
              f'{cab:5d} {gan:5d} {per:7d}')

    print('\nordenes para comparar:')
    pub = {'A 59637501 (0,532)': 0.532, 'tail_only 59637508 (0,532)': 0.532,
           'B 59681180 (0,529)': 0.529, 'sin VT ~59704742 (0,483)': 0.483}
    porn = sorted(((sum(rr(L[k][m], lab[m][0]) for m in np250 if m in L[k])
                    / max(sum(1 for m in np250 if m in L[k]), 1)), k)
                  for k in L if k in pub)
    print('  por np250, de peor a mejor: ' + ' < '.join(f'{k} ({v:.5f})' for v, k in porn))
    porp = sorted((pub[k], k) for k in pub if k in L)
    print('  por publico, de peor a mejor: ' + ' < '.join(f'{k} ({v:.3f})' for v, k in porp))


if __name__ == '__main__':
    main()

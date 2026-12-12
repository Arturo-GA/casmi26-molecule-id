"""EXP102: where the truth actually sits in each list - rank 1, 2-3, 4-10, 11-25, out - by subpanel.

MRR hides this: a panel can gain while nothing enters the top 25, and it can lose heads while the
mean barely moves. "out" is the only column that no amount of re-ranking can fix.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
F = {
    'A (arm1)': R / 'exp100/out/w_base/submission_arm1.csv',
    'B (arm1)': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'C': R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv',
}


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in F.items()}
    sp = pd.read_parquet(R / 'exp100/out/w_base/effective_query_spectra.parquet',
                         columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}

    def cubo(keys, t):
        if t not in keys:
            return 'fuera'
        i = keys.index(t) + 1
        return '1' if i == 1 else '2-3' if i <= 3 else '4-10' if i <= 10 else '11-25'

    COLS = ['1', '2-3', '4-10', '11-25', 'fuera']
    grupos = [(pn, [m for m, v in lab.items() if v[2] == pn])
              for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext', 'np250')]
    grupos += [('357 limpias', [m for m, v in lab.items() if v[1] != 'np250']),
               ('74 timsTOF', [m for m, v in lab.items() if v[1] != 'np250' and m in tims])]

    for nombre, ms in grupos:
        print(f'\n{nombre} (n={len(ms)})')
        print(f'  {"lista":10s}' + ''.join(f'{c:>8s}' for c in COLS))
        for k in F:
            c = {x: 0 for x in COLS}
            for m in ms:
                c[cubo(L[k][m], lab[m][0])] += 1
            print(f'  {k:10s}' + ''.join(f'{c[x]:8d}' for x in COLS))


if __name__ == '__main__':
    main()

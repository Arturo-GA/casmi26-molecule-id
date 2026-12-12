"""EXP102: molecules where A and B disagree on rank 1, and who is right.

A = the 0.532 replay (exp100/out/w_base). B = the no-STRAT replay (exp101/out_nostrat), the stack
behind submission 59681180. Reported for the clean 357 and, separately, for np250 - the np250 column
is there to be discounted, since 248 of its 250 are memorised in the official train.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

A = ROOT / 'exp100/out/w_base/submission.csv'
# B's panel replay DOES exist: exp100/out/w_nostrat, the "exacta (w_nostrat)" replica named in
# investigacion/segundo_final.md. My first search missed it because I capped the listing at 20 lines
# and w_base sorts first. exp101/out_nostrat/submission.csv is a different thing: B's 400-row TEST
# submission, which has no truth and cannot answer who is right.
B = ROOT / 'exp100/out/w_nostrat/submission.csv'


def heads(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for m, s in d.iloc[:, :2].values:
        first = s.split(';')[0]
        out[m] = (p7.mk(first), first)
    return out


def main():
    ha, hb = heads(A), heads(B)
    print(f'A {len(ha)} listas ({A.parent.name}) | B {len(hb)} listas ({B.parent.name})')
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))

    rows = []
    for m, v in lab.items():
        if m not in ha or m not in hb:
            continue
        ka, kb = ha[m][0], hb[m][0]
        if ka == kb:
            continue
        rows.append({'mid': m, 'grupo': 'np250' if v[1] == 'np250' else 'limpias',
                     'panel': v[2], 'A_ok': ka == v[0], 'B_ok': kb == v[0],
                     'A_smiles': ha[m][1], 'B_smiles': hb[m][1]})

    for grp in ('limpias', 'np250'):
        sel = [r for r in rows if r['grupo'] == grp]
        n = len(sel)
        a = sum(r['A_ok'] for r in sel)
        b = sum(r['B_ok'] for r in sel)
        print(f'\n{grp}: {n} moleculas con puesto 1 distinto')
        if not n:
            continue
        print(f'   acierta solo A: {a} | acierta solo B: {b} | ninguna: {n - a - b}')
        per = {}
        for r in sel:
            d = per.setdefault(r['panel'], [0, 0, 0])
            d[0] += 1
            d[1] += r['A_ok']
            d[2] += r['B_ok']
        for p, d in sorted(per.items()):
            print(f'   {p:9s} n={d[0]:3d} | A {d[1]:3d} | B {d[2]:3d} | ninguna {d[0] - d[1] - d[2]}')

    out = HERE / 'ab_cabezas.csv'
    pd.DataFrame(rows).to_csv(out, index=False, encoding='utf-8')
    print(f'\ndetalle por molecula: {out}')


if __name__ == '__main__':
    main()

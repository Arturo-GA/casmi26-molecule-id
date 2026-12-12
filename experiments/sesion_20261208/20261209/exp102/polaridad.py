"""EXP102: molecules carrying BOTH polarities, in the hidden-visible test and in the 607 panel.

Motive: pv_fp.molecule_logits averages the mode (mode ~ 0, a value never seen in training) and takes
the median precursor across adducts. If a mixed-polarity list is measurably worse, that averaging is
the suspect.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

TEST = ROOT / 'exp92/np_input/comp/test.parquet'
W = ROOT / 'exp100/out/w_base'


def pol(a):
    a = str(a)
    return 'neg' if a.rstrip().endswith('-') else 'pos'


def main():
    t = pd.read_parquet(TEST, columns=['molecule_id', 'adduct'])
    t['p'] = t['adduct'].map(pol)
    g = t.groupby('molecule_id')['p'].agg(set)
    both = sum(len(s) == 2 for s in g)
    print(f'test visible: {len(g)} moleculas | ambas polaridades {both} '
          f'({100 * both / len(g):.1f}%) | solo pos {sum(s == {"pos"} for s in g)} | '
          f'solo neg {sum(s == {"neg"} for s in g)}')

    # panel: polarity per molecule from the effective query spectra actually used
    q = pd.read_parquet(W / 'effective_query_spectra.parquet')
    col = 'molecule_id' if 'molecule_id' in q.columns else q.columns[0]
    ac = 'adduct' if 'adduct' in q.columns else None
    if ac is None:
        print('no adduct column in the panel spectra:', list(q.columns)[:12])
        return
    q['p'] = q[ac].map(pol)
    gp = q.groupby(col)['p'].agg(set)

    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    clean = {m: v for m, v in lab.items() if v[1] != 'np250'}
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}

    cells = {'ambas': [], 'solo pos': [], 'solo neg': []}
    for m, v in clean.items():
        if m not in lists or m not in gp.index:
            continue
        s = gp.loc[m]
        k = 'ambas' if len(s) == 2 else ('solo pos' if s == {'pos'} else 'solo neg')
        keys = [p7.mk(x) for x in lists[m][:25]]
        r = keys.index(v[0]) + 1 if v[0] in keys else None
        cells[k].append((1. / r if r else 0., r == 1, v[2]))

    print('\npanel limpio (357):')
    for k, rows in cells.items():
        if not rows:
            print(f'  {k:9s} n=  0')
            continue
        n = len(rows)
        print(f'  {k:9s} n={n:3d} | MRR {sum(x[0] for x in rows) / n:.5f} | '
              f'top-1 {sum(x[1] for x in rows)}/{n}')
    mixed = cells['ambas']
    if mixed:
        per = {}
        for rr, t1, p in mixed:
            per.setdefault(p, []).append((rr, t1))
        print('  desglose de "ambas" por panel:')
        for p, rows in sorted(per.items()):
            print(f'    {p:9s} n={len(rows):3d} | MRR {sum(x[0] for x in rows) / len(rows):.5f} | '
                  f'top-1 {sum(x[1] for x in rows)}/{len(rows)}')


if __name__ == '__main__':
    main()

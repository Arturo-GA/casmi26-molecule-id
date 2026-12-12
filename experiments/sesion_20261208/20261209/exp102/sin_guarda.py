"""EXP102: counterfactual - what happens on the lists the library guard pins, if it is not applied.

frozen_candidate_evidence.parquet stores several per-candidate ranks from different points of the
stack. Reordering by one of the earlier ranks is the closest thing to "the guard off" that the replay
allows WITHOUT re-running the pipeline, and it is an approximation, not the real B''. Stated here so
the number is read for what it is.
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
GUARD = 0.825

ev = pd.read_parquet(W / 'frozen_candidate_evidence.parquet')
lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}

print('rangos disponibles por candidata:',
      [c for c in ev.columns if c.endswith('rank')])
print('no nulos:', {c: int(ev[c].notna().sum()) for c in ev.columns if c.endswith('rank')})

lm = ev.groupby('molecule_id')['library_max'].max()


def rr(keys, tk):
    return 1. / (keys.index(tk) + 1) if tk in keys else 0.


for alt in [c for c in ev.columns if c.endswith('rank') and c != 'main_rank']:
    print(f'\n### reordenando por {alt} (la guarda no se aplica) ###')
    for grp, pick in (('limpias', lambda v: v[1] != 'np250'),
                      ('np250', lambda v: v[1] == 'np250')):
        for band, test in ((f'lib_max >= {GUARD}', lambda x: x >= GUARD),
                           ('todo el subconjunto', lambda x: True)):
            ms = [m for m, v in lab.items()
                  if pick(v) and m in lists and m in lm.index and test(lm.loc[m])]
            if not ms:
                continue
            b = a = 0.
            t1b = t1a = up = down = 0
            for m in ms:
                tk = lab[m][0]
                cur = [p7.mk(s) for s in lists[m][:25]]
                g = ev[ev['molecule_id'] == m]
                g = g[g[alt].notna()].sort_values(alt)
                new = [p7.mk(s) for s in g['smiles'].tolist()][:25]
                if not new:
                    new = cur
                rb, ra = rr(cur, tk), rr(new, tk)
                b += rb
                a += ra
                t1b += cur[:1] == [tk]
                t1a += new[:1] == [tk]
                up += ra > rb
                down += ra < rb
            n = len(ms)
            print(f'  {grp:8s} {band:22s} n={n:3d} | MRR {b / n:.5f} -> {a / n:.5f} '
                  f'({(a - b) / n:+.5f}) | top-1 {t1b} -> {t1a} | suben {up} bajan {down}')

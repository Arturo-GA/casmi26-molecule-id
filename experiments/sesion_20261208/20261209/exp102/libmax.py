"""EXP102: distribution of library_max on the panel, and the share below the 0.825 guard.

Needed for two things: the fraction of the panel whose rank 1 is NOT pinned by the library guard,
and the precondition for P53 - if almost every molecule already sits at a low library_max, then
attenuating popularity by f(library_max) is just "less popularity for everyone", not a targeted rule.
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
mcol = 'molecule_id' if 'molecule_id' in ev.columns else ev.columns[0]
print('columnas:', list(ev.columns))
lm = ev.groupby(mcol)['library_max'].max()
print(f'\nlibrary_max por molecula: n={len(lm)}')

lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}

for grp, pick in (('limpias', lambda v: v[1] != 'np250'), ('np250', lambda v: v[1] == 'np250')):
    ms = [m for m, v in lab.items() if pick(v) and m in lists and m in lm.index]
    vals = lm.loc[ms]
    low = [m for m in ms if vals.loc[m] < GUARD]
    print(f'\n{grp}: n={len(ms)}')
    print(f'  library_max  min {vals.min():.4f} | p25 {vals.quantile(.25):.4f} | '
          f'mediana {vals.median():.4f} | p75 {vals.quantile(.75):.4f} | max {vals.max():.4f}')
    print(f'  por debajo de {GUARD}: {len(low)} ({100 * len(low) / len(ms):.1f}%)')
    for sel, nm in ((low, f'lib_max < {GUARD}'), ([m for m in ms if m not in low], f'lib_max >= {GUARD}')):
        if not sel:
            continue
        t1 = t2 = 0
        rr = 0.
        for m in sel:
            keys = [p7.mk(s) for s in lists[m][:25]]
            tk = lab[m][0]
            r = keys.index(tk) + 1 if tk in keys else None
            t1 += r == 1
            t2 += bool(r and r <= 2)
            rr += 1. / r if r else 0.
        n = len(sel)
        print(f'  {nm:18s} n={n:3d} | MRR {rr / n:.5f} | top-1 {t1}/{n} ({100 * t1 / n:.1f}%) | '
              f'verdad en los dos primeros {t2}/{n} ({100 * t2 / n:.1f}%)')

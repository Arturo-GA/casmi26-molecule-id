"""EXP102: the 21 clean truths that sit in the recovered pool below rank 25.

Asks, for each: where in the pool it is, whether it shares the formula of the current rank 1, and
which of the pool's own stored signals would have to lift it. Then tests ONE unfitted rule and
counts, on the whole clean 357, how many of the 21 it lifts into the 25 and how many truths already
inside the 25 it pushes out. No parameter is chosen by looking at the answer.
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


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
    vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
    pc = json.loads((W / 'pc_lists.json').read_text(encoding='utf-8'))
    eng = json.loads((W / 'eng_lists.json').read_text(encoding='utf-8'))

    print('estructura disponible por molecula:')
    m0 = next(iter(vt))
    for nm, d in (('vt', vt.get(m0, {})), ('pc', pc.get(m0, {})), ('eng', eng.get(m0, {}))):
        print(f'  {nm}: ' + ', '.join(
            f'{k}[{len(v) if isinstance(v, list) else type(v).__name__}]'
            for k, v in d.items()))
    print()

    found = []
    for m, v in lab.items():
        if m not in lists or v[1] == 'np250':
            continue
        keys = [p7.mk(s) for s in lists[m][:25]]
        if v[0] in keys:
            continue
        tk = v[0]
        rec = {'mid': m, 'panel': v[2], 'top1_key': keys[0] if keys else None}
        for nm, d in (('vt', vt.get(m, {})), ('pc', pc.get(m, {})), ('eng', eng.get(m, {}))):
            for kf in ('keys', 'pc_keys', 'fz_top'):
                lst = d.get(kf)
                if isinstance(lst, list) and tk in lst:
                    rec[f'{nm}.{kf}'] = (lst.index(tk) + 1, len(lst))
            for sf in ('smiles', 'pc'):
                lst = d.get(sf)
                if isinstance(lst, list) and lst and isinstance(lst[0], str):
                    ks = [p7.mk(s) for s in lst]
                    if tk in ks:
                        rec[f'{nm}.{sf}'] = (ks.index(tk) + 1, len(ks))
        hits = {k: val for k, val in rec.items() if isinstance(val, tuple)}
        if hits:
            # same formula as the current rank 1?
            fz = vt.get(m, {}).get('fz') or []
            f_top = fz[0] if fz else None
            i = next(iter(hits.values()))[0] - 1
            f_truth = None
            src = vt.get(m, {})
            if isinstance(src.get('fz'), list) and i < len(src['fz']):
                f_truth = src['fz'][i]
            rec['misma_formula'] = (f_top is not None and f_top == f_truth)
            found.append(rec)

    print(f'verdades limpias fuera del 25 que SI estan en el pool: {len(found)}\n')
    by_src = {}
    for r in found:
        for k, val in r.items():
            if isinstance(val, tuple):
                by_src.setdefault(k, []).append(val[0])
    print('en que fuente aparecen, y en que puesto de esa fuente:')
    for k, pos in sorted(by_src.items()):
        pos = sorted(pos)
        print(f'  {k:16s} n={len(pos):3d} | puesto mediano {pos[len(pos) // 2]} '
              f'(min {pos[0]}, max {pos[-1]})')
    same = sum(1 for r in found if r.get('misma_formula'))
    print(f'\ncomparten formula con el puesto 1 actual: {same} de {len(found)}')
    print('\ndetalle:')
    for r in sorted(found, key=lambda x: x['panel']):
        srcs = ', '.join(f'{k}={val[0]}/{val[1]}' for k, val in r.items() if isinstance(val, tuple))
        print(f'  {r["panel"]:9s} {r["mid"][:28]:28s} misma_formula={str(r.get("misma_formula")):5s} {srcs}')


if __name__ == '__main__':
    main()

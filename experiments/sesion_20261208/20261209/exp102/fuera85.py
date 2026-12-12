"""EXP102: the truths that fall outside the top 25 - are they recoverable at all?

reparto.py showed the single biggest block on the clean 357 is "outside the list": 85 molecules,
0.238 of MRR that no reranker can touch. This asks where those truths actually are:
  - in the recovered pool below rank 25 (a reranker with a bigger window could reach them),
  - in the VT block (the vector-tail candidates), or
  - nowhere at all (only better candidate generation can help).
Split clean 357 vs np250, because np250 is memorised and would flatter the numbers.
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


def keyset(smis):
    out = set()
    for s in smis or ():
        try:
            k = p7.mk(s)
        except Exception:
            continue
        if k:
            out.add(k)
    return out


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
    vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
    pc = json.loads((W / 'pc_lists.json').read_text(encoding='utf-8'))
    eng = json.loads((W / 'eng_lists.json').read_text(encoding='utf-8'))

    tally = {}
    ranks = {}
    for m, v in lab.items():
        if m not in lists:
            continue
        grp = 'np250' if v[1] == 'np250' else 'limpias'
        keys = [p7.mk(s) for s in lists[m][:25]]
        if v[0] in keys:
            continue                      # inside the 25, not our subject
        tk = v[0]
        d = vt.get(m, {})
        p = pc.get(m, {})
        e = eng.get(m, {})
        pool = set(d.get('keys') or []) | set(p.get('pc_keys') or [])
        pool |= keyset(d.get('smiles')) | keyset(p.get('pc')) | keyset(e.get('smiles'))
        pool |= set(e.get('keys') or [])
        where = ('en el fondo del pool' if tk in pool else 'en ninguna parte')
        tally.setdefault(grp, {}).setdefault(where, 0)
        tally[grp][where] += 1
        if tk in pool:
            # median depth: position in the full list if we can order it
            full = [p7.mk(s) for s in lists[m]]
            if tk in full:
                ranks.setdefault(grp, []).append(full.index(tk) + 1)

    for grp in ('limpias', 'np250'):
        d = tally.get(grp, {})
        n = sum(d.values())
        print(f'{grp}: {n} verdades fuera del top 25')
        for k, c in sorted(d.items()):
            print(f'   {k:22s} {c:4d}  ({100 * c / n:.1f}%)' if n else f'   {k} {c}')
        r = sorted(ranks.get(grp, []))
        if r:
            print(f'   de las recuperables, puesto mediano en la lista completa: '
                  f'{r[len(r) // 2]} (min {r[0]}, max {r[-1]}, n={len(r)})')
        print()


if __name__ == '__main__':
    main()

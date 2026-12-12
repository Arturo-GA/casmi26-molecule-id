"""EXP102: adducts and precursor m/z for the 21 clean truths that sit in the pool below rank 25."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'

lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
vt = json.loads((W / 'vt_lists.json').read_text(encoding='utf-8'))
eng = json.loads((W / 'eng_lists.json').read_text(encoding='utf-8'))
pc = json.loads((W / 'pc_lists.json').read_text(encoding='utf-8'))

q = pd.read_parquet(W / 'effective_query_spectra.parquet')
mcol = 'molecule_id' if 'molecule_id' in q.columns else q.columns[0]
pcol = next((c for c in ('precursor_mz', 'prec_mz', 'precursor') if c in q.columns), None)
print('columnas de espectros:', [c for c in q.columns][:10], '| precursor:', pcol)

rows = []
for m, v in lab.items():
    if m not in lists or v[1] == 'np250':
        continue
    keys = [p7.mk(s) for s in lists[m][:25]]
    if v[0] in keys:
        continue
    src = pos = tot = None
    if v[0] in (vt.get(m, {}).get('keys') or []):
        src, tot = 'vt (cola vectorial, CON puntaje s)', len(vt[m]['keys'])
        pos = vt[m]['keys'].index(v[0]) + 1
    elif v[0] in (pc.get(m, {}).get('pc_keys') or []):
        src, tot = 'pc (candidatas de pool, con pc_fz)', len(pc[m]['pc_keys'])
        pos = pc[m]['pc_keys'].index(v[0]) + 1
    elif v[0] in (eng.get(m, {}).get('keys') or []):
        src, tot = 'eng (ingenieria, SIN puntaje)', len(eng[m]['keys'])
        pos = eng[m]['keys'].index(v[0]) + 1
    if src is None:
        continue
    g = q[q[mcol] == m]
    ads = sorted(set(str(a) for a in g['adduct'])) if 'adduct' in g.columns else []
    mz = f'{g[pcol].median():.4f}' if pcol and len(g) else '-'
    rows.append((v[2], m, ','.join(ads) or '-', mz, src, f'{pos}/{tot}'))

print(f'\n| panel | molecula | aducto(s) | m/z precursor | canal | puesto en el canal |')
print('|---|---|---|---|---|---|')
for r in sorted(rows):
    print('| ' + ' | '.join(r) + ' |')
print(f'\ntotal: {len(rows)}')

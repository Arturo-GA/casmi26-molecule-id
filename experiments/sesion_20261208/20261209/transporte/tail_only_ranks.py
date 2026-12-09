"""Per-query truth rank of Exp19 tail-only (no head changes) on the 294 native .531 replays.

Rebuilds tail-only lists exactly as exp19/tail_only/verify_panel.py does (embedded promote,
no_head=True) and writes the truth rank (0 = absent from top 25) next to the baseline rank.
Checks that the baseline rank recomputed here equals paired.csv for all 294 queries.
"""
import ast, json, sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
TO = ROOT / 'exp19/tail_only'
src = (TO / 'tail_only_runtime.py').read_text(encoding='utf-8')
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'promote')
ns = {'canonical': canonical}
exec(compile(ast.Module([fn], []), 'promote', 'exec'), ns)
promote = ns['promote']
PAR = ROOT / 'exp19/competition_candidate/parity'
BASES = {'rypar': ROOT / 'exp03/base531/results', 'ciead': ROOT / 'exp03/base531/ciead/results',
         'myco': ROOT / 'exp07/base531/results'}
LABELS = {'rypar': ROOT / 'exp03/panel/labels.json', 'ciead': ROOT / 'exp03/panel/ciead/labels.json',
          'myco': ROOT / 'exp07/myco_panel/labels.json'}


def rank(lst, truth):
    for i, s in enumerate(lst[:25]):
        if canonical(s) == truth:
            return i + 1
    return 0


rows = []
for panel in ('rypar', 'ciead', 'myco'):
    truth = {r['molecule_id']: r['truth_metric_key'] for r in json.loads(LABELS[panel].read_bytes())}
    base = pd.read_csv(BASES[panel] / 'replay_ranked.csv', dtype=str, keep_default_na=False)
    full = pd.read_csv(PAR / f'{panel}_head_tail.csv', dtype=str, keep_default_na=False)
    assert list(base.molecule_id) == list(full.molecule_id)
    proposals, tails = {}, {}
    for (mid, b), f in zip(base.itertuples(index=False), full.smiles):
        bl, fl = b.split(';'), f.split(';')
        bkeys = {canonical(s) for s in bl}
        if canonical(fl[0]) != canonical(bl[0]):
            proposals[mid] = fl[0]
        trail = []
        for s in reversed(fl[1:]):
            if canonical(s) in bkeys:
                break
            trail.append(s)
        if trail:
            tails[mid] = [[(canonical(s), s)] for s in reversed(trail)]
    tail_only, _ = promote(base, proposals, tails, no_head=True)
    for mid, b, t in zip(base.molecule_id, base.smiles, tail_only.smiles):
        rows.append(dict(panel=panel, mid=mid, base_rank_check=rank(b.split(';'), truth[mid]),
                         tail_only_rank=rank(t.split(';'), truth[mid])))
out = pd.DataFrame(rows)
paired = pd.read_csv(ROOT / 'exp64/paired.csv')
m = paired.merge(out, on=['panel', 'mid'], validate='1:1')
assert len(m) == 294, len(m)
bad = (m.base_rank_check != m.baseline_rank).sum()
print('baseline mismatches', bad)
assert bad == 0
m[['panel', 'mid', 'tail_only_rank']].to_csv(HERE / 'tail_only_ranks.csv', index=False)
print('rescued', int(((m.baseline_rank == 0) & (m.tail_only_rank > 0)).sum()),
      'lost', int(((m.baseline_rank > 0) & (m.tail_only_rank == 0)).sum()),
      'first_changed', int(((m.baseline_rank == 1) != (m.tail_only_rank == 1)).sum()))

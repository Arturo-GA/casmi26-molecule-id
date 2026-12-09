"""Check the tail-only promote() on the three local panels (parity outputs of Exp19).

For each panel we take the base 0.531 list and the head+tail parity output, recover
the head proposal (new first place) and the tail additions (trailing new identities),
replay the embedded promote() with no_head=False (must reproduce the parity output
byte for byte) and with no_head=True (must never touch place 1, and only the last
three places may differ).
"""
import ast, json, sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
src = (HERE / 'tail_only_runtime.py').read_text(encoding='utf-8')
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'promote')
ns = {'canonical': canonical}
exec(compile(ast.Module([fn], []), 'promote', 'exec'), ns)
promote = ns['promote']
PAR = HERE.parent / 'competition_candidate' / 'parity'
BASES = {'rypar': ROOT / 'exp03/base531/results', 'ciead': ROOT / 'exp03/base531/ciead/results',
         'myco': ROOT / 'exp07/base531/results'}  # same 0.531 bases as check_parity.py
report = {}
for panel in ('rypar', 'ciead', 'myco'):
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
    replay, _ = promote(base, proposals, tails, no_head=False)
    tail_only, changes = promote(base, proposals, tails, no_head=True)
    stats = dict(rows=len(base), head_proposals=len(proposals), rows_with_tail=len(tails),
                 replay_equals_parity=bool((replay.smiles == full.smiles).all()),
                 tail_only_changed_rows=len(changes), first_place_changed=0, max_changed_positions=0,
                 earliest_changed_position=None, over_25=0, duplicates=0, null=0)
    for b, t in zip(base.smiles, tail_only.smiles):
        bl, tl = b.split(';'), t.split(';')
        stats['over_25'] += len(tl) > 25
        keys = [canonical(s) for s in tl]
        stats['duplicates'] += len(keys) != len(set(keys))
        stats['null'] += any(not s.strip() for s in tl)
        if canonical(tl[0]) != canonical(bl[0]):
            stats['first_place_changed'] += 1
        diff = [i + 1 for i in range(max(len(bl), len(tl))) if i >= len(bl) or i >= len(tl) or bl[i] != tl[i]]
        if diff:
            stats['max_changed_positions'] = max(stats['max_changed_positions'], len(diff))
            e = stats['earliest_changed_position']
            stats['earliest_changed_position'] = min(diff) if e is None else min(e, min(diff))
    report[panel] = stats
print(json.dumps(report, indent=1))
(HERE / 'verify_panel.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

"""EXP102: kernel = 59637501 (arm1, the 0.532 family) with one extra cell at the very end, MASS-TOP8.

MASS-TOP8 re-orders positions 2..8 of each list so candidates inside the timsTOF mass band
(|ppm - (-1.5)| <= 7) come first; rank 1 is never touched, nothing is added or dropped, the tail
9..25 stays byte-identical, the rule is idempotent and any error keeps submission.csv unchanged.
Measured offline on our panels: p63 +0.0008 (1 win, 0 losses), p294 +0.0001, np250 0.
Credit: cell written by hewulayu (casmi26-lb-0-512 lineage); we only append it unmodified.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SLUG = 'casmi26-0532-mt8'
src = (HERE / 'mt8_cell.py').read_text(encoding='utf-8')
assert "if 'ROOT' in globals() and 'COMP' in globals():" in src and 'mt8_run()' in src

d = ROOT / 'exp98/kernels/arm1'
meta0 = json.loads((d / 'kernel-metadata.json').read_text())
nb = json.loads((d / meta0['code_file']).read_text(encoding='utf-8'))
txt = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])  # noqa: E731
assert not any('MASS-TOP8' in txt(c) for c in nb['cells']), 'MASS-TOP8 already present'
nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src})

out = HERE / 'kernels' / 'mt8'
out.mkdir(parents=True, exist_ok=True)
fn = SLUG + '.ipynb'
(out / fn).write_text(json.dumps(nb), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(
    json.dumps(dict(meta0, id='jarturo/' + SLUG, title=SLUG, code_file=fn), indent=2))
print('cells', len(nb['cells']), '-> ', out / fn)

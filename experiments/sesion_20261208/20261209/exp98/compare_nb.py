"""EXP98: compare cosmorin's Iter17 notebooks with our sealed 0.531 base cells."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'ext_cosmorin532'


def code(path):
    nb = json.loads(Path(path).read_bytes())
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]
base_nb = ROOT / 'baseline/kaggle_v1/casmi26-lb-0-531-neural-rank-1-swap.ipynb'
base = code(base_nb)
mn = code(EXT / 'casmi26-0-532-iter17-method-note/casmi26-0-532-iter17-method-note.ipynb')
k1 = code(EXT / 'casmi26-0532-repro-iter17-keep1/casmi26-0532-repro-iter17-keep1.ipynb')
print('code cells base', len(base), 'method-note', len(mn), 'keep1', len(k1))
bs = {h(s) for s in base}
for name, cells in (('method-note', mn), ('keep1', k1)):
    extra = [i for i, s in enumerate(cells) if h(s) not in bs]
    missing = [i for i, s in enumerate(base) if h(s) not in {h(x) for x in cells}]
    print(name, 'cells not in base:', extra, 'base cells missing:', missing, [len(cells[i]) for i in extra])
print('method-note vs keep1 extra cells identical:', [h(s) for s in mn if h(s) not in bs] == [h(s) for s in k1 if h(s) not in bs])

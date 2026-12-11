"""EXP101 kernels, from the submitted 59637501 notebook (exp98/kernels/arm1: 0.532 Iter17 + FRNet protected + Exp19 tail):
  nostrat       : STRAT_ON = False (the only change)                       -> P-1
  nostrat_prior : STRAT_ON = False + final popularity-prior cell (ranks 2-25) -> P-1 + H-3b"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / 'exp98/kernels/arm1'
meta0 = json.loads((SRC / 'kernel-metadata.json').read_text())
nb0 = json.loads((SRC / meta0['code_file']).read_text(encoding='utf-8'))
prior = (HERE / 'prior_cell.py').read_text(encoding='utf-8')
SLUG = {'nostrat': 'casmi26-0532-nostrat-frnet-tail', 'nostrat_prior': 'casmi26-0532-nostrat-prior-frnet-tail'}
for name, slug in SLUG.items():
    nb = json.loads(json.dumps(nb0))
    hits = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        if '\nSTRAT_ON = True\n' in s:
            s = s.replace('\nSTRAT_ON = True\n', '\nSTRAT_ON = False   # EXP101 P-1: STRAT removed (never adds on our replays)\n')
            c['source'] = s; hits += 1
    assert hits == 1, hits
    if name == 'nostrat_prior':
        nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': prior})
    out = HERE / 'kernels' / name
    out.mkdir(parents=True, exist_ok=True)
    fn = slug + '.ipynb'
    (out / fn).write_text(json.dumps(nb), encoding='utf-8')
    meta = dict(meta0, id='jarturo/' + slug, title=slug, code_file=fn)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(name, (out / fn).stat().st_size)

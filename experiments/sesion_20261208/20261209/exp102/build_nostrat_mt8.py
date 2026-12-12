"""Build the kernel for the second final's variant: no STRAT + MASS-TOP8, from the 0.532 arm1 notebook.

Two edits, both minimal and both checked:
  1. cell 39's `STRAT_ON = True` becomes False - the single change that produced 59681180 (public 0.529),
     which the clean 357-molecule panel prefers over the base by +0.0156.
  2. the MASS-TOP8 cell is appended as the last code cell, exactly as in the mt8 kernel: it only
     partitions ranks 2..8 by the timsTOF mass band and never touches rank 1.
Everything else, including the sealed public pipeline and its sha256 assertions, is left untouched.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'exp98/kernels/arm1/casmi26-0532-iter17-frnet-exp19tail.ipynb'
CELL = HERE / 'mt8_cell.py'
DST = HERE / 'kernels/nostrat_mt8'
KID = 'jarturo/casmi26-0529-nostrat-mt8'

nb = json.loads(SRC.read_text(encoding='utf-8'))
code = [c for c in nb['cells'] if c['cell_type'] == 'code']
assert not any('MASS-TOP8' in ''.join(c['source']) for c in code), 'MASS-TOP8 already present'

hits = 0
for c in code:
    src = ''.join(c['source'])
    if 'STRAT_ON = True' in src:
        src = src.replace('STRAT_ON = True', 'STRAT_ON = False')
        c['source'] = src.splitlines(keepends=True)
        hits += 1
assert hits == 1, f'expected exactly one STRAT_ON switch, found {hits}'

body = CELL.read_text(encoding='utf-8-sig')
assert 'mt8_run()' in body and "if 'ROOT' in globals()" in body
nb['cells'].append({'cell_type': 'code', 'execution_count': None, 'metadata': {},
                    'outputs': [], 'source': body.splitlines(keepends=True)})

DST.mkdir(parents=True, exist_ok=True)
name = 'casmi26-0529-nostrat-mt8.ipynb'
(DST / name).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')

meta = json.loads((HERE / 'kernels/mt8/kernel-metadata.json').read_text(encoding='utf-8-sig'))
meta['id'] = KID
meta['title'] = 'casmi26-0529-nostrat-mt8'
meta['code_file'] = name
(DST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
print(f'built {DST / name} with {len(nb["cells"])} cells; STRAT_ON switched off, MASS-TOP8 appended')

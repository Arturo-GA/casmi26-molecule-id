"""C0: ultimo paso local del payload. Divide cada entrada del runner por modo (el runner original puntua el positivo y
la copia gl_runner_neg.py el negativo) y escribe la verdad de las 500 moleculas de validacion, que el pod necesita para
elegir entre A y AC (no son moleculas de paneles; la verdad de los paneles nunca sale de private/).

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\finalize_payload.py

Escribe payload/runner_<conjunto>_pos.json y _neg.json, payload/val_truth.json y results/finalize.json.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAY = HERE / 'payload'
rep = {}
for sset in ('val', 'decide', 'other', 'wide'):
    lst = json.loads((PAY / f'runner_{sset}.json').read_text(encoding='utf-8'))
    out = {'pos': [], 'neg': []}
    for x in lst:
        modes = {s['mode'] for s in x['spectra']}
        assert len(modes) == 1 and modes <= {1, -1}, (x['mid'], modes)
        out['pos' if modes == {1} else 'neg'].append(x)
    for m, v in out.items():
        (PAY / f'runner_{sset}_{m}.json').write_text(json.dumps(v, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    rep[sset] = {m: len(v) for m, v in out.items()}
cd = pd.read_parquet(HERE / 'private' / 'cands.parquet')
it = pd.read_parquet(HERE / 'private' / 'items.parquet')
vt = cd[cd.is_truth & cd.mid.isin(set(it.mid[it.set == 'val']))]
assert vt.mid.is_unique
(PAY / 'val_truth.json').write_text(json.dumps(dict(zip(vt.mid, vt.cand)), separators=(',', ':')), encoding='utf-8')
rep['val_truth'] = int(len(vt))
(HERE / 'results' / 'finalize.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps(rep))

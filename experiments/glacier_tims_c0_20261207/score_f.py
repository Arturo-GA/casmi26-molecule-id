"""C0: referencia F = MetFrag-lite sin entrenar (experiments/sigbench_20261202/data/aux/frag_rescore.py, configuracion
por defecto) sobre las mismas entradas del runner que GLACIER: mismos items, candidatas y espectros (PROTOCOL 5, F).
CPU local; no mira ningun resultado del pod.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\score_f.py

Escribe results/score_F_<conjunto>.json con el formato de salida del runner: {mid: {smiles: puntaje | null}}.
Los aductos van con el nombre del test ([M+CHO2]- de ms-pred vuelve a ser [M+CH2O2-H]-, el que frag_rescore conoce).
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('frag_rescore', ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'aux' / 'frag_rescore.py')
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)
BACK = {'[M+CHO2]-': '[M+CH2O2-H]-'}
T0 = time.time()
cache = {}
rep = {}
for sset in ('val', 'decide', 'other', 'wide'):
    lst = json.loads((HERE / 'payload' / f'runner_{sset}.json').read_text(encoding='utf-8'))
    out, nulls = {}, 0
    for x in lst:
        sp = [dict(mz=np.asarray(s['mz'], np.float64), it=np.asarray(s['it'], np.float64), prec=float(s['prec']),
                   adduct=BACK.get(s['adduct'], s['adduct']), mode=int(s['mode'])) for s in x['spectra']]
        sc = fr.score_molecule(sp, x['cands'], cache=cache)
        d = {c: (float(v) if v is not None and np.isfinite(v) else None) for c, v in zip(x['cands'], sc)}
        nulls += sum(v is None for v in d.values())
        out[x['mid']] = d
    (HERE / 'results' / f'score_F_{sset}.json').write_text(json.dumps(out, allow_nan=False), encoding='utf-8')
    rep[sset] = dict(items=len(out), candidates=sum(len(v) for v in out.values()), nulls=nulls)
    print(f'[{time.time() - T0:6.1f}s] {sset}: {rep[sset]}', flush=True)
rep['config'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in fr.DEFAULT_CFG.items()}
rep['seconds'] = round(time.time() - T0, 1)
(HERE / 'results' / 'score_F.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')

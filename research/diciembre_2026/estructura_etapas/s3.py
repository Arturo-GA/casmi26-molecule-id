"""S-3: cobertura (verdad en top-25) y primer puesto por snapshot en las 294; entradas y salidas de la verdad por etapa."""
import json, sys, pandas as pd
from functools import lru_cache
from pathlib import Path
sys.path.insert(0, '/home/user/s8/experiments/sesion_20261208/20261209/exp100/pod2')
from metric_key import metric_key
R = Path('/home/user/s8/experiments/sesion_20261208')
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results')}
SN = ['submission_before_mass_lead', 'submission_pre_n1c', 'submission_pre_n1c_dl1', 'submission_pre_dualsync', 'submission_pre_apex_extlib',
      'submission_pre_p5tail', 'submission_pre_fr325', 'submission_pre_aprior', 'submission_pre_npx', 'submission_pre_e180x',
      'submission_before_vt', 'submission_before_agree', 'submission_pre_overlay', 'submission_pre_strat']
mk = lru_cache(None)(lambda s: metric_key(s) if s else None)
cov = {s: [] for s in SN}
for name, (ld, d) in SETS.items():
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((R / ld / 'labels.json').read_bytes())}
    for s in SN:
        S = dict(pd.read_csv(R / d / (s + '.csv'), dtype=str, keep_default_na=False).iloc[:, :2].values)
        for m, t in lab.items():
            K = [mk(x) for x in S.get(m, '').split(';')[:25]]
            cov[s].append((name + m, t in K, bool(K) and K[0] == t))
prev = None
for s in SN:
    c = dict((m, a) for m, a, _ in cov[s]); top = sum(b for _, _, b in cov[s])
    line = f'{s:30s} cobertura={sum(c.values())} top1={top}'
    if prev:
        line += f'  entra={sum(c[m] and not prev[m] for m in c)} sale={sum(prev[m] and not c[m] for m in c)}'
    print(line); prev = c

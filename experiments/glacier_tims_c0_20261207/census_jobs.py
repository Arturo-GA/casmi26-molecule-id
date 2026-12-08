"""C0 (linea C), censo de trabajo de inferencia: predicciones de GLACIER que pide puntuar los paneles, por brazo.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\census_jobs.py

Una prediccion = (candidata, aducto, cubeta de energia de 5 eV) distinta dentro de una molecula, como en gl_runner.py.
Candidatas: ISO-cerca = verdadera + hasta 19 isomeros del pool; ISO-amplio = verdadera + hasta N isomeros al azar.
Solo cuenta; no puntua nada. Escribe results/census_jobs.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LB = ROOT / 'experiments' / 'fp_sim_teacher_b0_20261207'
N_NEAR, WIDE = 19, (99, 49)
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+CH2O2-H]-']
p = pd.read_parquet(LB / 'private' / 'panels.parquet')
meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet', columns=['sid', 'lib', 'adduct', 'ce_mean'])
pm = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'formula'])
iso = pm.drop_duplicates('key').groupby('formula').key.nunique()
m = meta[meta.sid.isin(set(p.sid)) & meta.adduct.isin(ADDUCTS)].copy()
ce = m.ce_mean.astype(float)
m['ceb'] = np.where(np.isfinite(ce), np.maximum(5.0, np.round(ce / 5.0) * 5.0), -1.0)   # -1 = sin energia ('sum')
rep = {}
for panel, g in p.groupby('panel'):
    lib = 9 if panel == 'P3' else 0
    gi = g.set_index('sid')
    for add in ADDUCTS:
        mm = m[(m.lib == lib) & (m.adduct == add) & m.sid.isin(set(g.sid))]
        if mm.empty:
            continue
        conds = mm.groupby('sid').ceb.nunique()
        others = (gi.formula.reindex(conds.index).map(lambda f: iso.get(f, 1)) - 1).clip(lower=0)
        row = dict(molecules=int(len(conds)), spectra=int(len(mm)), conditions=int(conds.sum()),
                   near=int(((np.minimum(others, N_NEAR) + 1) * conds).sum()))
        for w in WIDE:
            row[f'wide{w}'] = int(((np.minimum(others, w) + 1) * conds).sum())
        rep[f'{panel} {add}'] = row
dec = [k for k in rep if k.split()[0] != 'P3' and k.split()[1] in ('[M+H]+', '[M-H]-')]
rep['per_arm'] = dict(
    decision_near=sum(rep[k]['near'] for k in dec),
    other_near=sum(v['near'] for k, v in rep.items() if k not in dec),
    wide49_P1_P1b=sum(rep[k]['wide49'] for k in dec if k.split()[0] in ('P1', 'P1b')),
    wide99_all=sum(v['wide99'] for v in rep.values() if isinstance(v, dict) and 'wide99' in v))
rep['seconds'] = round(time.time() - T0, 1)
(HERE / 'results' / 'census_jobs.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps(rep, indent=1))

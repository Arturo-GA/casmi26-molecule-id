"""C0 (linea C), censo de candidatas: isomeros del pool por molecula de panel (ISO-cerca e ISO-amplio de PROTOCOL 4.3).

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\census_cands.py

Solo cuenta candidatas y su parecido con la verdadera; no puntua nada. Escribe results/census_cands.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LB = ROOT / 'experiments' / 'fp_sim_teacher_b0_20261207'
N_NEAR, N_WIDE, MIN_CANDS = 19, 99, 4
p = pd.read_parquet(LB / 'private' / 'panels.parquet')
pm = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'smiles', 'formula'])
pm = pm[pm.formula.isin(set(p.formula))].drop_duplicates('key')
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return gen.GetFingerprint(m) if m is not None else None


by_f = {f: g for f, g in pm.groupby('formula')}
rows = []
for r in p.itertuples(index=False):
    g = by_f.get(r.formula)
    others = g[g.key != r.ik14] if g is not None else pm.iloc[:0]
    tf = fp(r.smiles)
    ofp = [fp(s) for s in others.smiles]
    ok = [i for i, f in enumerate(ofp) if f is not None]
    sims = np.array(DataStructs.BulkTanimotoSimilarity(tf, [ofp[i] for i in ok])) if (tf is not None and ok) else np.array([])
    s_sorted = np.sort(sims)[::-1]
    near = s_sorted[:N_NEAR]
    rows.append(dict(panel=r.panel, n_isomers=int(len(ok)), n_near=int(len(near)),
                     near_max=float(near[0]) if len(near) else None,
                     near_min=float(near[-1]) if len(near) else None,
                     n_wide=int(min(len(ok), N_WIDE))))
d = pd.DataFrame(rows)
rep = {}
for panel, g in d.groupby('panel'):
    total = g.n_near + 1
    rep[panel] = dict(molecules=int(len(g)), decision_eligible=int((total >= MIN_CANDS).sum()),
                      cands_near_median=float(np.median(total)), cands_wide_median=float(np.median(g.n_wide + 1)),
                      nearest_rival_tanimoto_median=float(np.nanmedian(g.near_max.astype(float))),
                      nearest_rival_tanimoto_q10_q90=np.nanpercentile(g.near_max.astype(float), [10, 90]).round(3).tolist(),
                      rank19_tanimoto_median=float(np.nanmedian(g.near_min.astype(float))))
rep['seconds'] = round(time.time() - T0, 1)
(HERE / 'results' / 'census_cands.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps(rep, indent=1))

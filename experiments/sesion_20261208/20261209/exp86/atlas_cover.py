"""Which sister-children pools can be scored with locally cached public ICEBERG/GLACIER atlas MGFs?"""
import glob, json, os, re, sys
from pathlib import Path
from collections import defaultdict

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402

mgfs = defaultdict(dict)
for f in glob.glob(str(ROOT / '**' / '*.mgf'), recursive=True):
    name = os.path.basename(f)
    m = re.match(r'(?:(iceberg|glacier)_)?([A-Za-z0-9]+)_(pos|neg)\.mgf$', name)
    if not m:
        continue
    model = m.group(1) or ('iceberg' if 'iceberg' in f.lower() else 'glacier' if 'glacier' in f.lower() else '?')
    mgfs[(m.group(2), m.group(3))][model] = f
print('cached windows', len(mgfs))
L = pd.read_csv(HERE / 'links.csv')
D = pd.read_csv(HERE / 'frnet_pool.csv')
rows = []
for name, (folder, results) in PANELS.items():
    labels = {r['molecule_id']: r for r in json.loads((folder / 'labels.json').read_bytes())}
    sp = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet', columns=['molecule_id', 'adduct'])
    for q, g in sp.groupby('molecule_id'):
        sub = L[(L.panel == name) & (L.q == q)]
        if sub.empty:
            continue
        m = Chem.MolFromSmiles(labels[q]['smiles'])
        f = CalcMolFormula(m) if m else None
        signs = {'pos' if a.endswith('+') else 'neg' for a in g.adduct}
        avail = {s: sorted(mgfs.get((f, s), {})) for s in signs}
        rows.append(dict(panel=name, mid=q, formula=f, avail=json.dumps(avail),
                         any_window=any(bool(v) for v in avail.values())))
R = pd.DataFrame(rows)
M = R.merge(D[D.arm == 'real'][['mid', 'base_rank', 'truth_in_pool']], on='mid', how='left')
print('queries with sister', len(R), 'with cached window', int(R.any_window.sum()))
print('covered misses with window', int((M.truth_in_pool.fillna(False) & M.any_window).sum()), 'of', int(M.truth_in_pool.fillna(False).sum()))
M.to_csv(HERE / 'atlas_cover.csv', index=False)

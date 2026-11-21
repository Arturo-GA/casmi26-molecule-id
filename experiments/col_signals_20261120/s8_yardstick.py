"""S8: yardstick — how much does a SECOND spectral model add to the public-recipe scorer, compared with the
new column signals?  Same pairs (tag s7), weights on half A, numbers on half B and np-examples. GPU interpreter."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
sys.path.insert(0, str(HERE))
from s3_fuse import DEV, fit_weights, hsplit, ranks  # noqa: E402

COMBOS = {'KIT': ['SPEC_KIT'], 'KIT+A1b': ['SPEC_KIT', 'SPEC_A1b'], 'KIT+A2': ['SPEC_KIT', 'SPEC_A2'],
          'KIT+NEWCOL': ['SPEC_KIT', 'PATTERN', 'ABS', 'RATIO', 'ENERGY'],
          'KIT+A1b+NEWCOL': ['SPEC_KIT', 'SPEC_A1b', 'PATTERN', 'ABS', 'RATIO', 'ENERGY'],
          'KIT+A1b+ALL': ['SPEC_KIT', 'SPEC_A1b', 'PATTERN', 'ABS', 'RATIO', 'ENERGY', 'SHAPE', 'ISO']}
TAG = sys.argv[1] if len(sys.argv) > 1 else 's7'
if TAG in ('s9', 's9lr'):
    NC = ['PATTERN', 'ABS', 'RATIO', 'ENERGY']
    COMBOS = {'KIT': ['SPEC_KIT'], 'HRALL': ['SPEC_HRALL'], 'KIT+HRALL': ['SPEC_KIT', 'SPEC_HRALL'],
              'KIT+A1b': ['SPEC_KIT', 'SPEC_A1b'], 'KIT+HRALL+A1b': ['SPEC_KIT', 'SPEC_HRALL', 'SPEC_A1b'],
              'KIT+PATTERN': ['SPEC_KIT', 'PATTERN'], 'KIT+NEWCOL': ['SPEC_KIT'] + NC,
              'KIT+HRALL+PATTERN': ['SPEC_KIT', 'SPEC_HRALL', 'PATTERN'],
              'KIT+HRALL+NEWCOL': ['SPEC_KIT', 'SPEC_HRALL'] + NC,
              'KIT+HRALL+A1b+NEWCOL': ['SPEC_KIT', 'SPEC_HRALL', 'SPEC_A1b'] + NC}
    if TAG == 's9lr':
        COMBOS.update({'LRALL': ['SPEC_LRALL'], 'KIT+LRALL': ['SPEC_KIT', 'SPEC_LRALL'], 'KIT+LRALL+HRALL': ['SPEC_KIT', 'SPEC_LRALL', 'SPEC_HRALL']})
cols = sorted({c for v in COMBOS.values() for c in v})
d = pd.read_parquet(R / f's3_pairs_{TAG}.parquet', columns=['q', 'is_true', 'same_formula'] + cols)
if len(sys.argv) > 2 and sys.argv[2] == 'FORMULA':
    d = d[d.same_formula]
    d = d[d.q.isin(d.groupby('q').size().loc[lambda x: x >= 2].index)]
qi = pd.read_parquet(R / f's3_queries_{TAG}.parquet').set_index('q')
qi['half'] = np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold])
qs = np.sort(d.q.unique())
code = pd.Series(np.arange(len(qs)), index=qs)
qc = torch.as_tensor(code[d.q.values].values.copy(), device=DEV)
tr = torch.as_tensor(d.is_true.values.copy(), device=DEV)
info = qi.loc[qs]
nq = len(qs)
Ft = torch.as_tensor(d[cols].values.astype(np.float32), device=DEV)
cnt = torch.zeros(nq, device=DEV).index_add_(0, qc, torch.ones(len(qc), device=DEV))
mean = torch.zeros(nq, Ft.shape[1], device=DEV).index_add_(0, qc, Ft) / cnt[:, None]
Fs = Ft / (((Ft - mean[qc]) ** 2).mean(0).sqrt() + 1e-9)
hA = torch.as_tensor(info.half.values == 'A', device=DEV)
mA = hA[qc]
qa = torch.nonzero(hA).squeeze(1)
remap = torch.full((nq,), -1, device=DEV, dtype=torch.long)
remap[qa] = torch.arange(len(qa), device=DEV)
rr, out = {}, {}
for name, feats in COMBOS.items():
    j = [cols.index(f) for f in feats]
    w, _ = fit_weights(Fs[mA][:, j], remap[qc[mA]], tr[mA], len(qa))
    rk = ranks((Fs[:, j] * torch.as_tensor(w, device=DEV)).sum(1), qc, tr, nq)
    rr[name] = np.where(rk <= 25, 1.0 / rk, 0.0)
rng = np.random.default_rng(0)
for name in COMBOS:
    out[name] = {}
    for half in ('B', 'NP'):
        m = info.half.values == half
        dd = pd.DataFrame({'s': info.scaffold.values[m], 'd': (rr[name] - rr['KIT'])[m]})
        g = dd.groupby('s').agg(d=('d', 'sum'), n=('d', 'size'))
        bs = [g.d.values[ix].sum() / g.n.values[ix].sum() for ix in (rng.integers(0, len(g), len(g)) for _ in range(500))]
        out[name][half] = {'mrr': float(rr[name][m].mean()), 'd': float(dd.d.mean()),
                           'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    b, n = out[name]['B'], out[name]['NP']
    print(f"{name:16s} B {b['mrr']:.4f} {b['d']:+.4f} [{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}] | NP {n['mrr']:.4f} {n['d']:+.4f} [{n['ci'][0]:+.4f},{n['ci'][1]:+.4f}]")
(R / f's8_yardstick_{TAG}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

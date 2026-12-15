"""S-1: procedencia del orden de los puestos 2-25. Base = 0,531 sin STRAT (P-1, C2 reaplicada).
Pertenencia y líder fijos; los puestos 2-25 se reordenan según el rango que tenían en un snapshot anterior."""
import json, sys, numpy as np, pandas as pd
from functools import lru_cache
from pathlib import Path
sys.path.insert(0, '/home/user/s8/experiments/sesion_20261208/20261209/exp100/pod2')
from metric_key import metric_key
R = Path('/home/user/s8/experiments/sesion_20261208')
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results')}
SNAPS = ['submission_before_mass_lead', 'submission_pre_n1c', 'submission_pre_n1c_dl1', 'submission_pre_dualsync', 'submission_pre_apex_extlib',
         'submission_pre_p5tail', 'submission_pre_fr325', 'submission_pre_aprior', 'submission_pre_uniq', 'submission_pre_npx',
         'submission_pre_e180x', 'submission_before_vt', 'submission_before_agree', 'submission_pre_overlay', 'submission_pre_strat']
mk = lru_cache(None)(lambda s: metric_key(s) if s else None)
def rd(d, f):
    p = R / d / (f + '.csv')
    return dict(pd.read_csv(p, dtype=str, keep_default_na=False).iloc[:, :2].values) if p.exists() else None
rows = []
for name, (ld, d) in SETS.items():
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((R / ld / 'labels.json').read_bytes())}
    fin, pre, bef = rd(d, 'replay_ranked'), rd(d, 'submission_pre_strat'), rd(d, 'replay_before_rank1')
    snaps = {s: rd(d, s) for s in SNAPS}
    for m, t in lab.items():
        if m not in fin: continue
        F, P, B = fin[m].split(';'), pre[m].split(';'), bef[m].split(';')
        N = list(P)
        if F[0] != B[0]: N = [F[0]] + [x for x in N if x != F[0]]
        K = [mk(x) for x in N[:25]]
        rec = dict(set=name, mid=m, base=1 / (K.index(t) + 1) if t in K else 0.0)
        ranks = {}
        for s, S in snaps.items():
            if S is None or m not in S: continue
            sk = [mk(x) for x in S[m].split(';')[:25]]
            pos = {}
            for i, k in enumerate(sk):
                pos.setdefault(k, i)
            ranks[s] = pos
            sc = [pos.get(k, 25 + i) for i, k in enumerate(K)]
            order = [0] + sorted(range(1, len(K)), key=lambda i: (sc[i], i))
            L = [K[i] for i in order]
            rec[s] = 1 / (L.index(t) + 1) if t in L else 0.0
        # Borda: media de rangos en todos los snapshots disponibles + el final
        sc = [np.mean([ranks[s].get(k, 25) for s in ranks] + [i]) for i, k in enumerate(K)]
        order = [0] + sorted(range(1, len(K)), key=lambda i: (sc[i], i))
        L = [K[i] for i in order]; rec['borda'] = 1 / (L.index(t) + 1) if t in L else 0.0
        rows.append(rec)
X = pd.DataFrame(rows); X.to_csv('/home/user/estr/s1_rows.csv', index=False)
rng = np.random.default_rng(9001)
print('n', len(X), 'base MRR', round(X.base.mean(), 4))
for c in SNAPS + ['borda']:
    if c not in X: continue
    x = X[X[c].notna()]; dd = (x[c] - x.base).to_numpy()
    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
    print(f'{c:30s} n={len(x)} d={dd.mean():+.4f} IC[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] up={int((dd>0).sum())} down={int((dd<0).sum())}')

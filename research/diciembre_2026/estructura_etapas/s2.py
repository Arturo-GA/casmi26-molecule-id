"""S-2: bloque de misma fórmula. Base = 0,531 sin STRAT. Líder fijo; en 2-25, primero las candidatas con la fórmula del líder
(orden relativo intacto), luego el resto. Variante 'k': solo sube las de misma fórmula hasta el puesto k. Control: fórmula de otra lista."""
import json, sys, numpy as np, pandas as pd
from functools import lru_cache
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
sys.path.insert(0, '/home/user/s8/experiments/sesion_20261208/20261209/exp100/pod2')
from metric_key import metric_key
R = Path('/home/user/s8/experiments/sesion_20261208')
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results')}
mk = lru_cache(None)(lambda s: metric_key(s) if s else None)
@lru_cache(None)
def fo(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None: return None
    f = CalcMolFormula(m); return f.rstrip('+-').split('+')[0].split('-')[0]
def rd(d, f):
    return dict(pd.read_csv(R / d / (f + '.csv'), dtype=str, keep_default_na=False).iloc[:, :2].values)
lists = []
for name, (ld, d) in SETS.items():
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((R / ld / 'labels.json').read_bytes())}
    fin, pre, bef = rd(d, 'replay_ranked'), rd(d, 'submission_pre_strat'), rd(d, 'replay_before_rank1')
    for m, t in lab.items():
        if m not in fin: continue
        F, P, B = fin[m].split(';'), pre[m].split(';'), bef[m].split(';')
        N = list(P)
        if F[0] != B[0]: N = [F[0]] + [x for x in N if x != F[0]]
        N = N[:25]
        lists.append((name, m, t, [mk(x) for x in N], [fo(x) for x in N]))
rr = lambda K, t: 1 / (K.index(t) + 1) if t in K else 0.0
def block(K, Fm, lf, kmax=25):
    same = [i for i in range(1, len(K)) if Fm[i] == lf]
    other = [i for i in range(1, len(K)) if Fm[i] != lf]
    if kmax < 25:
        same_up, same_rest = same[:kmax], same[kmax:]
        order = [0] + same_up + sorted(other + same_rest)
    else:
        order = [0] + same + other
    return [K[i] for i in order]
rng = np.random.default_rng(9001)
stats = dict(n=len(lists), truth_not1_in_list=0, truth_same_formula=0, lists_with_mixed=0)
for _, _, t, K, Fm in lists:
    if t in K and K[0] != t:
        stats['truth_not1_in_list'] += 1; stats['truth_same_formula'] += Fm[K.index(t)] == Fm[0]
    stats['lists_with_mixed'] += any(f != Fm[0] for f in Fm[1:])
print(stats)
base = np.array([rr(K, t) for _, _, t, K, _ in lists])
print('base MRR', base.mean().round(4))
def rep(lbl, v):
    dd = v - base; bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
    print(f'{lbl:28s} d={dd.mean():+.4f} IC[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] up={(dd>0).sum()} down={(dd<0).sum()}')
for k in (25, 3, 5, 10):
    rep(f'block k={k}', np.array([rr(block(K, Fm, Fm[0], k), t) for _, _, t, K, Fm in lists]))
# control: leader formula of a random other list
perm = rng.permutation(len(lists))
rep('control formula ajena', np.array([rr(block(K, Fm, lists[j][4][0]), t) for (_, _, t, K, Fm), j in zip(lists, perm)]))
for s in ('rypar', 'ciead', 'myco'):
    idx = [i for i, l in enumerate(lists) if l[0] == s]
    v = np.array([rr(block(lists[i][3], lists[i][4], lists[i][4][0]), lists[i][2]) for i in idx])
    print(s, len(idx), 'd=%+.4f' % (v - base[idx]).mean())

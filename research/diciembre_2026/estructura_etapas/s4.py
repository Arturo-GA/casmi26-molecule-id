"""S-4: un solo reordenador aprendido sobre los rangos que cada etapa dio a cada candidata (pertenencia fija = lista final sin STRAT).
Rasgos: log1p(rango) en 14 snapshots + rango final + misma fórmula que el líder. Regresión logística puntual.
Validación: dejar un panel fuera (Rypar/CIeaD/Myco). Brazos: KEEP1 (solo 2-25) y libre. Control: etiqueta en candidata al azar."""
import json, sys, pickle, os, numpy as np, pandas as pd
from functools import lru_cache
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, '/home/user/s8/experiments/sesion_20261208/20261209/exp100/pod2')
from metric_key import metric_key
R = Path('/home/user/s8/experiments/sesion_20261208')
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results'), 'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results')}
SN = ['submission_before_mass_lead', 'submission_pre_n1c', 'submission_pre_n1c_dl1', 'submission_pre_dualsync', 'submission_pre_apex_extlib',
      'submission_pre_p5tail', 'submission_pre_fr325', 'submission_pre_aprior', 'submission_pre_npx', 'submission_pre_e180x',
      'submission_before_vt', 'submission_before_agree', 'submission_pre_overlay']
mk = lru_cache(None)(lambda s: metric_key(s) if s else None)
@lru_cache(None)
def fo(s):
    m = Chem.MolFromSmiles(s) if s else None
    return CalcMolFormula(m) if m is not None else None
CACHE = '/home/user/estr/s4_lists.pkl'
if os.path.exists(CACHE):
    L = pickle.load(open(CACHE, 'rb'))
else:
    L = []
    rd = lambda d, f: dict(pd.read_csv(R / d / (f + '.csv'), dtype=str, keep_default_na=False).iloc[:, :2].values)
    for name, (ld, d) in SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((R / ld / 'labels.json').read_bytes())}
        fin, pre, bef = rd(d, 'replay_ranked'), rd(d, 'submission_pre_strat'), rd(d, 'replay_before_rank1')
        snaps = {s: rd(d, s) for s in SN}
        for m, t in lab.items():
            F, P, B = fin[m].split(';'), pre[m].split(';'), bef[m].split(';')
            N = list(P)
            if F[0] != B[0]: N = [F[0]] + [x for x in N if x != F[0]]
            N = N[:25]; K = [mk(x) for x in N]; Fm = [fo(x) for x in N]
            X = []
            for s in SN:
                pos = {}
                for i, k in enumerate(mk(x) for x in snaps[s].get(m, '').split(';')[:25]): pos.setdefault(k, i)
                X.append([np.log1p(pos.get(k, 29)) for k in K])
            X.append([np.log1p(i) for i in range(len(K))])
            X.append([float(f == Fm[0]) for f in Fm])
            L.append(dict(panel=name, mid=m, t=t, K=K, X=np.array(X).T))
    pickle.dump(L, open(CACHE, 'wb'))
rr = lambda K, t: 1 / (K.index(t) + 1) if t in K else 0.0
def apply(model, l, keep1):
    s = model.decision_function(l['X'])
    if keep1:
        order = [0] + sorted(range(1, len(s)), key=lambda i: (-s[i], i))
    else:
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
    return [l['K'][i] for i in order]
def fit(train, rng=None):
    X = np.vstack([l['X'] for l in train]); y = []
    for l in train:
        yy = np.zeros(len(l['K']))
        if rng is not None: yy[rng.integers(len(l['K']))] = 1
        elif l['t'] in l['K']: yy[l['K'].index(l['t'])] = 1
        y.append(yy)
    return LogisticRegression(C=1.0, max_iter=2000).fit(X, np.concatenate(y))
rng = np.random.default_rng(9001)
for keep1 in (True, False):
    for ctrl in (False, True):
        d_all, up, dn = [], 0, 0; t1g = t1l = 0
        for p in SETS:
            tr = [l for l in L if l['panel'] != p]; te = [l for l in L if l['panel'] == p]
            mdl = fit(tr, rng if ctrl else None)
            dp = []
            for l in te:
                new = apply(mdl, l, keep1); a, b = rr(l['K'], l['t']), rr(new, l['t'])
                dp.append(b - a); t1g += b == 1 and a != 1; t1l += a == 1 and b != 1
            print(f'  keep1={keep1} ctrl={ctrl} test={p:6s} n={len(te)} d={np.mean(dp):+.4f}')
            d_all += dp
        d = np.array(d_all); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f'KEEP1={keep1} control={ctrl}: d={d.mean():+.4f} IC[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] up={(d>0).sum()} down={(d<0).sum()} top1 +{t1g}/-{t1l}')
mdl = fit(L)
print('coef (todo 294):', dict(zip([s.replace('submission_', '') for s in SN] + ['final', 'misma_formula'], np.round(mdl.coef_[0], 2))))

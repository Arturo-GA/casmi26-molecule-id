"""EXP101 P-7: learned popularity prior on ranks 2-25 (rank 1 kept). Score s_i = -log1p(i) + sum_j w_j z_j(i), z = within-
list z-score of each component of pool_popularity.csv (pop, log1p n_depositors, log1p n_vendors, src_spectral_library,
src_metabolite_pathway, src_chebi, log1p_mesh). w fitted by conditional logit (softmax over ranks 2-25 with the rank
offset, L2) on lists whose truth sits in ranks 2-25; fit on the 294 and test on NP-250 + 63, then the reverse.
Baseline: H-3b (pop only, w=0.3). Control: components permuted within each list before fitting and testing.
Lists: the RunPod replay (exp100/out), w_novt/submission_arm1.csv (candidate to ship) and w_base/submission_arm1.csv."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

COLS = ['pop', 'n_depositors', 'n_vendors', 'src_spectral_library', 'src_metabolite_pathway', 'src_chebi', 'log1p_mesh']
P = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                usecols=['inchikey14'] + COLS)
P['n_depositors'] = np.log1p(P.n_depositors); P['n_vendors'] = np.log1p(P.n_vendors)
P = P.groupby('inchikey14')[COLS].max()
LAB = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text())
_mk = {}


def mk(s):
    if s not in _mk:
        try:
            _mk[s] = metric_key(s)
        except Exception:  # noqa: BLE001
            _mk[s] = None
    return _mk[s]


def feats(keys, rng=None):
    X = P.reindex([k if k else '' for k in keys]).to_numpy(dtype=float)
    for j in range(X.shape[1]):
        v = X[:, j]
        if np.isfinite(v).sum() < 2:
            X[:, j] = 0.0; continue
        v[~np.isfinite(v)] = np.nanmin(v[np.isfinite(v)])
        sd = v.std(); X[:, j] = (v - v.mean()) / sd if sd > 1e-9 else 0.0
    if rng is not None:
        X = X[rng.permutation(len(X))]
    return X


def build(path, rng=None):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = []
    for m, s in d.iloc[:, :2].values:
        if m not in LAB:
            continue
        K = [mk(x) for x in s.split(';')[:25]]
        out.append(dict(m=m, g=LAB[m][1], t=LAB[m][0], K=K, X=feats(K, rng)))
    return out


def order(r, w):
    K = r['K']
    sc = -np.log1p(np.arange(len(K))) + r['X'] @ w
    return [K[0]] + [K[i] for i in 1 + np.argsort(-sc[1:], kind='stable')]


def rr(K, t):
    return 1 / (K.index(t) + 1) if t in K else 0.0


def fit(rows, lam=1.0):
    tr = [(r, r['K'].index(r['t'])) for r in rows if r['t'] in r['K'][1:]]

    def nll(w):
        f, gr = lam * w @ w, 2 * lam * w
        for r, j in tr:
            X = r['X'][1:]; sc = -np.log1p(np.arange(1, len(r['K']))) + X @ w
            sc -= sc.max(); p = np.exp(sc); p /= p.sum()
            f -= np.log(p[j - 1] + 1e-12); gr -= X[j - 1] - p @ X
        return f, gr
    return minimize(nll, np.zeros(len(COLS)), jac=True, method='L-BFGS-B').x, len(tr)


def ci(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    rng = np.random.default_rng(9001)
    w_h3b = np.zeros(len(COLS)); w_h3b[0] = 0.3
    res = {}
    for name, path in (('novt_arm1', ROOT / 'exp100/out/w_novt/submission_arm1.csv'),
                       ('base_arm1', ROOT / 'exp100/out/w_base/submission_arm1.csv')):
        rows = build(path); rows_c = build(path, np.random.default_rng(7))
        for fit_g, test_g in (({'p294'}, {'np250', 'p63'}), ({'np250', 'p63'}, {'p294'})):
            key = f"{name}:fit{'+'.join(sorted(fit_g))}"
            w, ntr = fit([r for r in rows if r['g'] in fit_g])
            wc, _ = fit([r for r in rows_c if r['g'] in fit_g])
            rec = dict(w=dict(zip(COLS, np.round(w, 3).tolist())), w_ctrl=dict(zip(COLS, np.round(wc, 3).tolist())), n_fit=ntr)
            for g in sorted(test_g):
                T = [r for r in rows if r['g'] == g]; Tc = [r for r in rows_c if r['g'] == g]
                base = np.array([rr(r['K'], r['t']) for r in T])
                h3 = np.array([rr(order(r, w_h3b), r['t']) for r in T])
                lw = np.array([rr(order(r, w), r['t']) for r in T])
                cw = np.array([rr(order(r, wc), r['t']) for r in Tc])
                rec[g] = dict(n=len(T), base=round(base.mean(), 4), h3b=round(h3.mean(), 4), learned=round(lw.mean(), 4),
                              ctrl=round(cw.mean(), 4), learned_vs_h3b=[round((lw - h3).mean(), 4), ci(lw - h3, rng)],
                              learned_vs_base=[round((lw - base).mean(), 4), ci(lw - base, rng)],
                              ctrl_vs_base=[round((cw - base).mean(), 4), ci(cw - base, rng)])
            res[key] = rec
            print(key, json.dumps(rec))
    (HERE / 'p7.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

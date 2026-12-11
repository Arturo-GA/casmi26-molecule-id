"""EXP101 P-9: head arbiter between the base leader and the popularity prior's leader.
Active lists: the prior's leader (highest PubChem pop among the top 25) differs from the base rank 1 and the query has no
library match >= 0.8 (frozen_candidate_evidence library_max). Logistic model predicts "the prior's leader is right" from:
base rank of the prior's candidate, z(pop) of both and the difference, FRNet-4 mean logit of both and the difference,
library max, number of list candidates sharing the prior candidate's formula, both polarities present. Swap the leader
when p >= tau, tau = the lowest threshold on the fit set with >= 2 hits per error (and >= 1 hit). Fit on the 294 and test
on NP-250 + 63, then the reverse. Control: features permuted across active lists. Base lists: RunPod replay
exp100/out/w_novt/submission_arm1.csv (= 59704742). Criterion: >= +3 net firsts in both directions, CI > 0."""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp100'))
import p7  # noqa: E402
import f3  # noqa: E402

OUT = ROOT / 'exp100/out/w_novt'
CACHE = HERE / 'p9_logits.pkl'
FEAT = ['lrank', 'zp_lead', 'zp_top', 'zp_diff', 'fr_lead', 'fr_top', 'fr_diff', 'libmax', 'n_formula', 'two_pol']


def formula(s):
    try:
        return CalcMolFormula(Chem.MolFromSmiles(s))
    except Exception:  # noqa: BLE001
        return None


def build():
    sub = pd.read_csv(OUT / 'submission_arm1.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(OUT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib = ev.groupby('molecule_id').library_max.max().to_dict()
    panel = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet')
    pol = panel.groupby('molecule_id').ionization_mode.nunique().to_dict()
    pts = f3.SC['_f3_spectra'](panel)
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    rows = []
    for m, s in sub.iloc[:, :2].values:
        if m not in p7.LAB:
            continue
        S = s.split(';')[:25]
        K = [p7.mk(x) for x in S]
        pop = p7.P['pop'].reindex([k if k else '' for k in K]).to_numpy(dtype=float)
        if np.isfinite(pop).sum() < 2:
            continue
        v = pop.copy(); v[~np.isfinite(v)] = np.nanmin(v[np.isfinite(v)])
        z = (v - v.mean()) / (v.std() or 1.0)
        j = int(np.argmax(v))
        lm = float(lib.get(m, 0.0))
        if j == 0 or lm >= 0.8:
            continue
        if m not in cache:
            sp = pts.get(m, [])
            cache[m] = f3.fr_logits([S[0], S[j]], sp) if sp else np.array([np.nan, np.nan])
        fl = np.nan_to_num(np.asarray(cache[m], dtype=float))
        fs = [formula(x) for x in S]
        t, g = p7.LAB[m][0], p7.LAB[m][1]
        rows.append(dict(m=m, g=g, K=K, j=j, t=t, y=int(K[j] == t), top_ok=int(K[0] == t),
                         lrank=np.log1p(j), zp_lead=z[j], zp_top=z[0], zp_diff=z[j] - z[0], fr_lead=fl[1], fr_top=fl[0],
                         fr_diff=fl[1] - fl[0], libmax=lm, n_formula=sum(f == fs[j] for f in fs), two_pol=int(pol.get(m, 1) > 1)))
    CACHE.write_bytes(pickle.dumps(cache))
    return pd.DataFrame(rows)


def rr_after(r, swap):
    K = r['K']
    o = [K[r['j']]] + [k for i, k in enumerate(K) if i != r['j']] if swap else K
    return p7.rr(o, r['t'])


def run(A, fit_g, test_g, ctrl, rng):
    X = A[FEAT].to_numpy(dtype=float)
    if ctrl:
        X = X[np.random.default_rng(11).permutation(len(X))]
    fm, tm = A.g.isin(fit_g).to_numpy(), A.g.isin(test_g).to_numpy()
    sc = StandardScaler().fit(X[fm])
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X[fm]), A.y[fm])
    pf, pt = lr.predict_proba(sc.transform(X[fm]))[:, 1], lr.predict_proba(sc.transform(X[tm]))[:, 1]
    yf, of = A.y[fm].to_numpy(), A.top_ok[fm].to_numpy()
    tau = None
    for t in sorted(set(np.round(pf, 4)), reverse=True):
        h, e = int((yf[pf >= t]).sum()), int((of[pf >= t]).sum())
        if h >= 1 and h >= 2 * e:
            tau = t
    rec = dict(n_fit=int(fm.sum()), fit_pos=int(yf.sum()), tau=None if tau is None else float(tau))
    T = A[tm].reset_index(drop=True)
    sw = pt >= tau if tau is not None else np.zeros(len(T), bool)
    d = np.array([rr_after(r, s) - rr_after(r, False) for (_, r), s in zip(T.iterrows(), sw)])
    for g in test_g:
        gm = (T.g == g).to_numpy()
        n_all = int((A.g == g).sum())
        gained = int((sw & gm & (T.y == 1)).sum()); lost = int((sw & gm & (T.top_ok == 1)).sum())
        dd = np.concatenate([d[gm], np.zeros(sum(p7.LAB[m][1] == g for m in p7.LAB) - gm.sum())])  # per-panel MRR delta
        rec[g] = dict(active=n_all, swaps=int((sw & gm).sum()), gained=gained, lost=lost, net=gained - lost,
                      d=round(float(dd.mean()), 4), ci=p7.ci(dd, rng))
    rec['coef'] = dict(zip(FEAT, np.round(lr.coef_[0], 3).tolist()))
    return rec


def main():
    A = build()
    print('active lists', A.groupby('g').size().to_dict(), 'prior right', A.groupby('g').y.sum().to_dict(),
          'base right', A.groupby('g').top_ok.sum().to_dict())
    rng = np.random.default_rng(9001)
    res = {}
    for fit_g, test_g in ((['p294'], ['np250', 'p63']), (['np250', 'p63'], ['p294'])):
        for ctrl in (False, True):
            k = f"fit{'+'.join(fit_g)}{'_ctrl' if ctrl else ''}"
            res[k] = run(A, fit_g, test_g, ctrl, rng)
            print(k, json.dumps(res[k]))
    (HERE / 'p9.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

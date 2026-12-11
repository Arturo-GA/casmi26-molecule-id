"""EXP101 E-1: stacked reranker over the per-stage snapshots of the RunPod replay of the 0.532 without VT and STRAT
(exp100/out/w_novt, 607 queries). Candidates = top 25 of submission_arm1 (what 59704742 carries). Features per
candidate: -log1p(rank) it had in each stage snapshot (26 when absent), and "same formula as the arm1 leader".
Logistic regression (candidate is the truth); the list is re-sorted by its probability (rank 1 may move).
Arms: (a) 3 features (arm1 rank, pre_e160 rank, same formula); (b) all stage ranks + same formula, C=1;
(c) (b) + z(log pop). Reference: arm1 + H-3b (pop prior on ranks 2-25, w=0.3).
Fit 294 -> test NP-250 and 63; fit NP-250 -> test 294 and 63. Controls: shuffled labels; ranks permuted in list."""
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
import p7  # noqa: E402
import h3b  # noqa: E402

W = ROOT / 'exp100/out/w_novt'
SNAPS = ['submission_reference', 'submission_public0466', 'submission_pre_n1c', 'submission_pre_n1c_dl1',
         'submission_pre_apex_extlib', 'submission_pre_p5tail', 'submission_pre_fr325', 'submission_pre_aprior',
         'submission_pre_uniq', 'submission_pre_e180x', 'submission_before_vt', 'submission_pre_e160',
         'submission_pre_c2probe', 'submission_pre_neon17', 'submission_base0531', 'submission_arm1']
CACHE = HERE / 'e1_cache.pkl'


def formula(s):
    try:
        return CalcMolFormula(Chem.MolFromSmiles(s))
    except Exception:  # noqa: BLE001
        return None


def build():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    L = {}
    for sn in SNAPS:
        d = pd.read_csv(W / f'{sn}.csv', dtype=str, keep_default_na=False)
        L[sn] = {m: [p7.mk(x) for x in s.split(';')] for m, s in d.iloc[:, :2].values if m in p7.LAB}
    arm = pd.read_csv(W / 'submission_arm1.csv', dtype=str, keep_default_na=False)
    rows = []
    for m, s in arm.iloc[:, :2].values:
        if m not in p7.LAB:
            continue
        S = s.split(';')[:25]
        K = L['submission_arm1'][m][:25]
        fs = [formula(x) for x in S]
        R = np.full((len(K), len(SNAPS)), 26.0)
        for j, sn in enumerate(SNAPS):
            pos = {}
            for i, k in enumerate(L[sn].get(m, [])):
                pos.setdefault(k, i)
            for i, k in enumerate(K):
                if k in pos and pos[k] < 26:
                    R[i, j] = pos[k]
        pop = p7.P['pop'].reindex([k if k else '' for k in K]).to_numpy(dtype=float)
        v = pop.copy()
        if np.isfinite(v).sum() >= 2:
            v[~np.isfinite(v)] = np.nanmin(v[np.isfinite(v)]); zp = (v - v.mean()) / (v.std() or 1.0)
        else:
            zp = np.zeros(len(K))
        rows.append(dict(m=m, g=p7.LAB[m][1], t=p7.LAB[m][0], K=K, R=-np.log1p(R),
                         sf=np.array([float(f == fs[0] and f is not None) for f in fs]), zp=zp))
    CACHE.write_bytes(pickle.dumps(rows))
    return rows


def feats(r, arm, perm=None):
    R = r['R'] if perm is None else r['R'][perm]
    if arm == 'a':
        X = np.c_[R[:, SNAPS.index('submission_arm1')], R[:, SNAPS.index('submission_pre_e160')], r['sf']]
    else:
        X = np.c_[R, r['sf']]
        if arm == 'c':
            X = np.c_[X, r['zp']]
    return X


def ref_rr(r):
    return p7.rr(h3b.rerank(r['K'], [p7.P['pop'].get(k, np.nan) if k else np.nan for k in r['K']], 0.3), r['t'])


def run(rows, arm, fit_g, ctrl, rng):
    tr = [r for r in rows if r['g'] in fit_g]
    X = np.vstack([feats(r, arm, rng.permutation(len(r['K'])) if ctrl == 'perm' else None) for r in tr])
    y = np.concatenate([np.array([k == r['t'] for k in r['K']], float) for r in tr])
    if ctrl == 'label':
        y = rng.permutation(y)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X), y)
    out = {}
    for g in ('p294', 'np250', 'p63'):
        if g in fit_g:
            continue
        T = [r for r in rows if r['g'] == g]
        a, b = [], []
        for r in T:
            Xt = feats(r, arm, rng.permutation(len(r['K'])) if ctrl == 'perm' else None)
            p = lr.decision_function(sc.transform(Xt))
            o = [r['K'][i] for i in np.argsort(-p, kind='stable')]
            a.append(ref_rr(r)); b.append(p7.rr(o, r['t']))
        a, b = np.array(a), np.array(b); d = b - a
        out[g] = dict(ref=round(a.mean(), 4), new=round(b.mean(), 4), d=round(d.mean(), 4), ci=p7.ci(d, rng),
                      gained=int(((b == 1) & (a < 1)).sum()), lost=int(((a == 1) & (b < 1)).sum()))
    return out


def main():
    rows = build()
    rng = np.random.default_rng(9001)
    res = {}
    for fit_g in (('p294',), ('np250',)):
        for arm in ('a', 'b', 'c'):
            for ctrl in (None, 'label', 'perm'):
                if ctrl and arm != 'b':
                    continue
                k = f"fit{fit_g[0]}_{arm}{'_' + ctrl if ctrl else ''}"
                res[k] = run(rows, arm, set(fit_g), ctrl, rng)
                print(k, ' | '.join(f"{g} {v['ref']}->{v['new']} d={v['d']:+.4f} {v['ci']} +{v['gained']}/-{v['lost']}" for g, v in res[k].items()), flush=True)
    (HERE / 'e1.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

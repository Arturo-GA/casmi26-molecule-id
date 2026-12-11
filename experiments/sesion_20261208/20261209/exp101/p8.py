"""EXP101 P-8: LOTUS organism / family / genus / reference counts per structure (InChIKey-14) as an extra column on
ranks 2-25 (rank 1 kept) on top of H-3b: s_i = -log1p(i) + 0.3 z(pop) + w z(log1p count) (count 0 when not in LOTUS).
Weight chosen on the 294 and tested on NP-250 + 63, then the reverse. Control: the count column permuted within list.
Lists: RunPod replay exp100/out/w_novt/submission_arm1.csv (what 59704742 carries) and w_base/submission_arm1.csv."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import p7

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = 'C:/casmi_data/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table/'
G = pd.read_parquet(D + 'lotus_structure_genus.parquet')
NP = pd.read_parquet(D + 'natural_products.parquet', columns=['ik14', 'n_organisms', 'n_references']).groupby('ik14').max()
C = pd.DataFrame({'n_organisms': NP.n_organisms, 'n_references': NP.n_references,
                  'n_families': G.groupby('ik14').family.nunique(), 'n_genera': G.groupby('ik14').genus.nunique()})
C = np.log1p(C.fillna(0).astype(float))
FEATS = list(C.columns)
WS = [0.05, 0.1, 0.2, 0.3, 0.5]


def zc(K, col, perm=None):
    v = C[col].reindex([k if k else '' for k in K]).fillna(0.0).to_numpy()
    sd = v.std()
    z = (v - v.mean()) / sd if sd > 1e-9 else np.zeros(len(v))
    return z[perm] if perm is not None else z


def score_rows(rows, col, w, ctrl, rng):
    out = []
    for r in rows:
        K = r['K']
        perm = rng.permutation(len(K)) if ctrl else None
        sc = -np.log1p(np.arange(len(K))) + 0.3 * r['X'][:, 0] + w * zc(K, col, perm)
        o = [K[0]] + [K[i] for i in 1 + np.argsort(-sc[1:], kind='stable')]
        out.append(p7.rr(o, r['t']))
    return np.array(out)


def main():
    rng = np.random.default_rng(9001)
    res = {}
    w_h3b = np.zeros(len(p7.COLS)); w_h3b[0] = 0.3
    for name, path in (('novt_arm1', ROOT / 'exp100/out/w_novt/submission_arm1.csv'),
                       ('base_arm1', ROOT / 'exp100/out/w_base/submission_arm1.csv')):
        rows = p7.build(path)
        h3 = {g: np.array([p7.rr(p7.order(r, w_h3b), r['t']) for r in rows if r['g'] == g]) for g in ('p294', 'np250', 'p63')}
        for col in FEATS:
            for fit_g, test_g in ((['p294'], ['np250', 'p63']), (['np250', 'p63'], ['p294'])):
                fr = [r for r in rows if r['g'] in fit_g]
                h3f = np.concatenate([h3[g] for g in fit_g])
                gains = {w: (score_rows(fr, col, w, False, rng) - h3f).mean() for w in WS}
                wb = max(gains, key=gains.get)
                rec = dict(w=wb, fit_gain=round(float(gains[wb]), 4))
                for g in test_g:
                    T = [r for r in rows if r['g'] == g]
                    a = score_rows(T, col, wb, False, rng) - h3[g]
                    c = score_rows(T, col, wb, True, np.random.default_rng(5)) - h3[g]
                    rec[g] = dict(d=round(a.mean(), 4), ci=p7.ci(a, rng), ctrl=round(c.mean(), 4), ctrl_ci=p7.ci(c, rng),
                                  gained=int(((a > 0)).sum()), lost=int(((a < 0)).sum()))
                key = f"{name}:{col}:fit{'+'.join(fit_g)}"
                res[key] = rec
                print(key, json.dumps(rec))
    (HERE / 'p8.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

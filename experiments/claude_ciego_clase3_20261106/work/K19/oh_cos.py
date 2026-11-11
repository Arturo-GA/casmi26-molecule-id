import json, numpy as np, pandas as pd, collections
from pathlib import Path
exec(open('oh_class.py').read().split("rows = np.flatnonzero")[0])  # reuse classify + cls
W = np.load(D / 'w.npy', mmap_mode='r')
rows = np.flatnonzero(np.isin(ident, list(cls)) & (add == 0))
M = np.asarray(mz[rows]); Wt = np.asarray(W[rows]) ** 2
C = np.array([cls[int(ident[x])] for x in rows])
# steroid-fragment window: 140-340, hydrocarbon-type (mass defect check: exclude ions with N via simple list)
def vec(peaks):
    return [(m, i) for m, i in peaks if 140 <= m <= 340]
pk = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K19.json"))
for s in pk['spectra']:
    q = [(m, i) for m, i in s['peaks'] if 140 <= m <= 340 and not (abs(m-148.0603)<0.01 or abs(m-162.0761)<0.01 or abs(m-144.0656)<0.01 or abs(m-162.0636)<0.01)]
    qm = np.array([m for m, _ in q]); qw = np.sqrt(np.array([i for _, i in q])); qw /= np.linalg.norm(qw)
    sc = np.zeros(len(rows))
    cw = np.sqrt(np.where((M >= 140) & (M <= 340), Wt, 0)); nrm = np.linalg.norm(cw, axis=1); nrm[nrm == 0] = 1; cw = cw / nrm[:, None]
    for j, m in enumerate(qm):
        hit = np.abs(M - m) <= 0.005
        sc += (np.where(hit, cw, 0).max(axis=1)) * qw[j]
    print('== view', s['view'], 'n query peaks', len(q))
    for k in ('3X,7OH', '3X,12OH', '3X,6OH'):
        v = sc[C == k]
        print(f"  {k}: n={len(v)} mean={v.mean():.3f} median={np.median(v):.3f} p90={np.percentile(v,90):.3f} max={v.max():.3f}")
    top = np.argsort(-sc)[:10]
    for t in top:
        print('   ', round(sc[t],3), C[t], ids.loc[int(ident[rows[t]]), 'smiles'])

import json, numpy as np, pandas as pd, collections
exec(open('oh_class.py').read().split("cls = {}")[0])
cls = {}
for _, r in st.iterrows():
    s = classify(r.smiles)
    if s is None: continue
    if any(v in ('oxo','OR') for v in s.values()): continue
    oh = tuple(sorted(p for p, v in s.items() if v == 'OH' and p != 3))
    c3 = s.get(3, 'H')
    cls[r.i] = f"3{c3}|{','.join(map(str,oh)) or '-'}"
rows = np.flatnonzero(np.isin(ident, list(cls)) & (add == 0))
M = np.asarray(mz[rows]); C = np.array([cls[int(ident[x])] for x in rows])
targets = [229.1587, 297.2207, 229.1952, 211.1488, 175.1487, 201.1634, 161.1322, 213.1637, 199.1482, 187.1484, 157.1016, 159.1167]
cnt = collections.Counter(C)
print('class sizes (spectra):', {k: v for k, v in cnt.items() if v >= 20})
for k in sorted(cnt, key=lambda k: -cnt[k]):
    if cnt[k] < 20: continue
    sel = C == k
    line = ' '.join(f"{t:.1f}:{(np.abs(M[sel]-t)<=0.004).any(axis=1).mean():.2f}" for t in targets)
    print(f"{k:12s} n={cnt[k]:4d} {line}")

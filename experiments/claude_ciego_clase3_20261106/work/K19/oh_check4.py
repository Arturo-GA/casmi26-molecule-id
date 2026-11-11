import json, numpy as np, pandas as pd, collections
exec(open('oh_check2.py').read().split("targets = ")[0])
targets = {'C16H21O 229.1587':229.1587, 'C21H29O 297.2213':297.2213, 'C16H19O 227.1430':227.1430, 'C21H27O 295.2056':295.2056,
           'C16H23O 231.1743':231.1743, 'C21H31O 299.2369':299.2369, 'C24H37O2 357.2788':357.2788, 'C24H35O2 355.2632':355.2632,
           'C19H27O 271.2056':271.2056, 'C19H25O 269.1900':269.1900}
cnt = collections.Counter(C)
for k in sorted(cnt, key=lambda k: -cnt[k]):
    if cnt[k] < 100: continue
    sel = C == k
    print(f"{k:12s} n={cnt[k]:4d} " + ' '.join(f"{lab.split()[1]}:{(np.abs(M[sel]-t)<=0.004).any(axis=1).mean():.2f}" for lab, t in targets.items()))
pk = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K19.json"))
for s in pk['spectra']:
    print('view', s['view'], [ (lab, i) for lab, t in targets.items() for m, i in s['peaks'] if abs(m - t) <= 0.006])

import sys, json
import numpy as np
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
X = ct._analog_index()
mz = X['mz']; w = X['w']
print('shape', mz.shape, w.shape)
ids = X['ids']
targets = {'C8H7S+':135.0263, 'C9H8NS+':162.0372, 'C9H9N2S+':177.0481, 'C10H9N2S+':189.0481}
tol = 0.004
mode = np.asarray(X['mode'])
ident = np.asarray(X['ident'])
prec = np.asarray(X['prec'])
pos = np.flatnonzero(mode == 1)
hits = {k: np.zeros(len(mode), bool) for k in targets}
for st in range(0, len(pos), 200000):
    ix = pos[st:st+200000]
    m = np.asarray(mz[ix], np.float32)
    for k, t in targets.items():
        hits[k][ix] = (np.abs(m - t) <= tol).any(axis=1)
combo = hits['C8H7S+'] & hits['C9H9N2S+']
combo2 = hits['C8H7S+'] & hits['C9H8NS+']
for name, c in [('135&177', combo), ('135&162', combo2)]:
    rows = np.flatnonzero(c)
    print(name, 'spectra', len(rows))
    seen = {}
    for r in rows:
        i = int(ident[r])
        if i in seen: continue
        seen[i] = r
    for i, r in list(seen.items())[:60]:
        rr = ids.iloc[i]
        flags = ''.join('1' if hits[k][r] else '0' for k in targets)
        print(f"  {flags} prec {prec[r]:.4f} {rr.formula:<14} {rr.smiles}")

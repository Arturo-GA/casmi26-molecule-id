import json, numpy as np, pandas as pd, collections
from pathlib import Path
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
P = Path(__file__).resolve().parents[2] / 'packets' / 'K04.json'
man = json.loads((D / 'manifest.json').read_text()); inv_add = {v: k for k, v in man['adducts'].items()}
mz = np.load(D / 'mz.npy', mmap_mode='r'); w = np.load(D / 'w.npy', mmap_mode='r')
mode = np.load(D / 'mode.npy'); ident = np.load(D / 'ident.npy'); add = np.load(D / 'adduct.npy')
ba = pd.read_csv('ba_identities.csv')
types = {'3oxo12OH': 'C1CCC2C3CCC4CC(=O)CCC4(C)C3CC(O)C12C', '3OH12oxo': 'C1CCC2C3CCC4CC(O)CCC4(C)C3CC(=O)C12C',
 '3OH7oxo': 'C1CCC2C3C(=O)CC4CC(O)CCC4(C)C3CCC12C', '3oxo7OH': 'C1CCC2C3C(O)CC4CC(=O)CCC4(C)C3CCC12C',
 '3OH6oxo': 'C1CCC2C3CC(=O)C4CC(O)CCC4(C)C3CCC12C', '3oxo6OH': 'C1CCC2C3CC(O)C4CC(=O)CCC4(C)C3CCC12C',
 'cholic': 'C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C', 'DCA': 'C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C',
 'CDCA': 'C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CCC12C', 'HDCA': 'C1CCC2C3CC(O)C4CC(O)CCC4(C)C3CCC12C',
 'MCA': 'C1CCC2C3C(O)C(O)C4CC(O)CCC4(C)C3CCC12C', 'LCA': 'C1CCC2C3CCC4CC(O)CCC4(C)C3CCC12C',
 '3oxoLCA': 'C1CCC2C3CCC4CC(=O)CCC4(C)C3CCC12C', 'dehydroCA': 'C1CCC2C3C(=O)CC4CC(=O)CCC4(C)C3CC(=O)C12C',
 '3oxo7OH12OH': 'C1CCC2C3C(O)CC4CC(=O)CCC4(C)C3CC(O)C12C', '7oxo3OH12OH': 'C1CCC2C3C(=O)CC4CC(O)CCC4(C)C3CC(O)C12C',
 '12oxo3OH7OH': 'C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(=O)C12C'}
def btype(s):
    for k, v in types.items():
        if s.endswith(v) and 'N' not in s[s.find(v)-12:]:
            return k
    return None
ba['t'] = [btype(s) for s in ba.smiles]
pk = np.array(json.loads(P.read_text())['spectra'][0]['peaks'])
excl = [123.0918, 124.0953, 144.0654, 98.0605, 107.0604, 116.0708, 226.1067, 198.0755]
keep = (pk[:, 0] > 140) & (pk[:, 0] < 400) & (pk[:, 1] >= 0.01)
for e in excl: keep &= np.abs(pk[:, 0] - e) > 0.01
q = pk[keep]; q = q[np.argsort(-q[:, 1])][:16]
qm = q[:, 0]; qw = np.sqrt(q[:, 1]); qw /= np.linalg.norm(qw)
tmap = dict(zip(ba.i, ba.t)); smap = dict(zip(ba.i, ba.smiles))
rows = np.flatnonzero(np.isin(ident, ba.i[ba.t.notna()].to_numpy()) & (mode == 1))
best = collections.defaultdict(list)
for i in rows:
    cm = np.asarray(mz[i]); cw = np.asarray(w[i]); sel = (cm > 140) & (cm < 400)
    if sel.sum() < 3: continue
    cm2 = cm[sel]; cw2 = cw[sel] / np.linalg.norm(cw[sel])
    match = np.abs(cm2[None, :] - qm[:, None]) <= 0.01
    sc = (np.where(match, qw[:, None] * cw2[None, :], 0)).max(1).sum()
    best[tmap[int(ident[i])]].append((sc, int(ident[i]), inv_add.get(int(add[i]))))
for t, l in sorted(best.items(), key=lambda kv: -np.mean(sorted([x[0] for x in kv[1]])[-10:])):
    l.sort(reverse=True)
    print(f"{t:<12} n={len(l):4d} max={l[0][0]:.3f} top10mean={np.mean([x[0] for x in l[:10]]):.3f} median={np.median([x[0] for x in l]):.3f}  best: {l[0][2]} {smap[l[0][1]][:70]}")

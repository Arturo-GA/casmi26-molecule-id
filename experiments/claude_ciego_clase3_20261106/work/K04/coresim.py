import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
P = Path(__file__).resolve().parents[2] / 'packets' / 'K04.json'
man = json.loads((D / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
mz = np.load(D / 'mz.npy', mmap_mode='r'); w = np.load(D / 'w.npy', mmap_mode='r')
mode = np.load(D / 'mode.npy'); ident = np.load(D / 'ident.npy'); prec = np.load(D / 'prec.npy'); add = np.load(D / 'adduct.npy')
ba = pd.read_csv('ba_identities.csv')
pk = np.array(json.loads(P.read_text())['spectra'][0]['peaks'])
excl = [123.0918, 124.0953, 144.0654, 98.0605, 107.0604, 116.0708, 226.1067, 198.0755]
keep = (pk[:, 0] > 140) & (pk[:, 0] < 400) & (pk[:, 1] >= 0.01)
for e in excl:
    keep &= np.abs(pk[:, 0] - e) > 0.01
q = pk[keep]; q = q[np.argsort(-q[:, 1])][:16]
qm = q[:, 0]; qw = np.sqrt(q[:, 1]); qw /= np.linalg.norm(qw)
print('query core peaks', np.round(np.sort(qm), 3))
idset = set(ba.i.tolist())
rows = np.flatnonzero(np.isin(ident, list(idset)) & (mode == 1))
res = []
for i in rows:
    cm = np.asarray(mz[i]); cw = np.asarray(w[i])
    sel = (cm > 140) & (cm < 400)
    if sel.sum() < 3: continue
    cm2 = cm[sel]; cw2 = cw[sel] / np.linalg.norm(cw[sel])
    match = np.abs(cm2[None, :] - qm[:, None]) <= 0.01
    sc = (np.where(match, qw[:, None] * cw2[None, :], 0)).max(1).sum()
    res.append((sc, int(match.any(1).sum()), i))
res.sort(reverse=True)
smi = dict(zip(ba.i, ba.smiles))
seen = set(); n = 0
for sc, nm, i in res:
    k = int(ident[i])
    if k in seen: continue
    seen.add(k); n += 1
    print(f"{sc:.3f} {nm:2d} {prec[i]:.3f} {inv_add.get(int(add[i]),'?'):<12} {smi[k]}")
    if n >= 45: break

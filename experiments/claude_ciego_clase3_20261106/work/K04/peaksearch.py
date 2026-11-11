import sys, json, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
man = json.loads((D / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
mz = np.load(D / 'mz.npy', mmap_mode='r'); w = np.load(D / 'w.npy', mmap_mode='r')
mode = np.load(D / 'mode.npy'); ident = np.load(D / 'ident.npy'); prec = np.load(D / 'prec.npy')
add = np.load(D / 'adduct.npy'); lib = np.load(D / 'lib.npy')
ids = pd.read_parquet(D / 'identities.parquet')
targets = [float(x) for x in sys.argv[1].split(',')]
tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.005
maxshow = int(sys.argv[3]) if len(sys.argv) > 3 else 60
pos = np.flatnonzero(mode == 1)
hits = np.ones(len(pos), bool)
wsum = np.zeros(len(pos), np.float32)
for st in range(0, len(pos), 200000):
    ix = pos[st:st+200000]
    cm = np.asarray(mz[ix], np.float32); cw = np.asarray(w[ix], np.float32)
    h = np.ones(len(ix), bool); ws = np.zeros(len(ix), np.float32)
    for t in targets:
        m = np.abs(cm - t) <= tol
        h &= m.any(1)
        ws += np.where(m, cw, 0).max(1)
    hits[st:st+200000] = h; wsum[st:st+200000] = ws
sel = pos[hits]; ws = wsum[hits]
print('spectra with all targets', len(sel), 'identities', len(set(ident[sel].tolist())))
seen = {}
for i, s in sorted(zip(sel, ws), key=lambda t: -t[1]):
    k = int(ident[i])
    if k in seen: continue
    seen[k] = 1
    r = ids.iloc[k]
    print(f"w{s:.2f} prec {prec[i]:.4f} {inv_add.get(int(add[i]),'?'):<12} {inv_lib.get(int(lib[i]),'?'):<10} {r.formula:<14} {r.smiles}")
    if len(seen) >= maxshow: break

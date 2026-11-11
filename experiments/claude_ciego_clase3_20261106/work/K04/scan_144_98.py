import json, numpy as np, pandas as pd, collections
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}; inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.asarray(np.load(d/"mode.npy", mmap_mode="r"))
mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r"); prec = np.asarray(np.load(d/"prec.npy", mmap_mode="r"))
add = np.asarray(np.load(d/"adduct.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
hits = collections.defaultdict(list)
N = mz.shape[0]
for st in range(0, N, 200000):
    M = np.asarray(mz[st:st+200000]); W = np.asarray(w[st:st+200000]).astype(np.float32)
    h144 = (np.abs(M-144.0655) < 0.004)
    h98 = (np.abs(M-98.0600) < 0.004)
    h162 = (np.abs(M-162.0761) < 0.004)
    a = h144.any(1) & h98.any(1) & (mode[st:st+200000]==1)
    # 144 must be among top 5 by weight
    for k in np.flatnonzero(a):
        row = st+k
        wv = W[k]; order = np.argsort(-wv)
        top5 = set(order[:5].tolist())
        i144 = np.flatnonzero(h144[k])[0]
        if i144 not in top5: continue
        rel = (wv**2)/(wv.max()**2)
        r162 = float(rel[np.flatnonzero(h162[k])[0]]) if h162[k].any() else 0.0
        hits[int(ident[row])].append((row, float(rel[i144]), float(rel[np.flatnonzero(h98[k])[0]]), r162))
print("identities", len(hits))
rows=[]
for i, lst in hits.items():
    r = ids.iloc[i]
    rows.append((len(lst), np.mean([x[1] for x in lst]), np.mean([x[3] for x in lst]), r.formula, r.mono_mass, r.smiles))
rows.sort(key=lambda t:(t[2], -t[1]))
for t in rows[:150]:
    print(f"n{t[0]:3d} r144 {t[1]:.2f} r162 {t[2]:.2f} {t[3]:<14} {t[4]:9.4f} {t[5]}")

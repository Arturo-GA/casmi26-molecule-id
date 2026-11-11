import sys, json
import numpy as np, pandas as pd
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
man = json.loads(open(T + "/manifest.json").read())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.load(T + "/ident.npy", mmap_mode='r')
prec = np.load(T + "/prec.npy", mmap_mode='r')
add = np.load(T + "/adduct.npy", mmap_mode='r')
lib = np.load(T + "/lib.npy", mmap_mode='r')
mz = np.load(T + "/mz.npy", mmap_mode='r')
w = np.load(T + "/w.npy", mmap_mode='r')
keys = sys.argv[1:]
identarr = np.asarray(ident)
maxn = 6
for k in keys:
    row = ids.index[ids.inchikey14 == k]
    if len(row) == 0:
        print(k, 'NOT IN TRAIN'); continue
    i = int(row[0]); r = ids.iloc[i]
    sp = np.flatnonzero(identarr == i)
    print(f"== {k} {r.formula} {r.smiles}  nspec={len(sp)}")
    for s in sp[:40]:
        a = inv_add.get(int(add[s]), '?')
        if a != '[M+H]+': continue
        m = np.asarray(mz[s], float); ww = np.asarray(w[s], float)
        ok = m > 0
        m, ww = m[ok], ww[ok]
        inten = ww**2; inten = inten / inten.max()
        o = np.argsort(-inten)
        pk = ' '.join(f"{m[j]:.4f}:{inten[j]:.3f}" for j in o)
        print(f"  [{inv_lib.get(int(lib[s]))} {a} prec {prec[s]:.4f}] {pk}")

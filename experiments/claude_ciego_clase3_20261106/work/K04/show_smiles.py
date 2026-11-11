import json, numpy as np, pandas as pd, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}; inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.asarray(np.load(d/"mode.npy", mmap_mode="r"))
mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r"); prec = np.asarray(np.load(d/"prec.npy", mmap_mode="r"))
add = np.asarray(np.load(d/"adduct.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
targets = sys.argv[1:]
smi2i = {s:i for i,s in enumerate(ids.smiles.values)}
for t in targets:
    i = smi2i.get(t)
    if i is None: print("not found", t); continue
    rows = [q for q in np.flatnonzero(ident == i) if mode[q]==1]
    print("==", ids.iloc[i].formula, t, len(rows))
    for q in rows[:8]:
        pk = sorted([(float(a), float(b)) for a,b in zip(mz[q], w[q]) if a>0], key=lambda x:-x[1])
        s = " ".join(f"{a:.3f}:{b**2/(pk[0][1]**2):.2f}" for a,b in pk[:16])
        print(f"   {inv_lib[int(lib[q])]:<10} {inv_add.get(int(add[q]),'?'):<12} prec {float(prec[q]):.3f} | {s}")

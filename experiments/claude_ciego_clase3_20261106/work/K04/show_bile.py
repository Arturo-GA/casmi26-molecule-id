import json, numpy as np, pandas as pd, collections, sys
from pathlib import Path
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}
inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
df = pd.read_pickle(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/bile_conj.pkl")
ident = np.load(d/"ident.npy", mmap_mode="r"); mode = np.load(d/"mode.npy", mmap_mode="r")
add = np.load(d/"adduct.npy", mmap_mode="r"); lib = np.load(d/"lib.npy", mmap_mode="r")
prec = np.load(d/"prec.npy", mmap_mode="r"); mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r")
ident = np.asarray(ident)
def acid_of(fr):
    # acyl+H formula -> add O
    import re
    st = [f for f in fr if f.startswith("C24") or f.startswith("C25") or f.startswith("C26")]
    return st
sel_amine = sys.argv[1] if len(sys.argv)>1 else "C5H9NO4"
sel_core = sys.argv[2] if len(sys.argv)>2 else None
maxshow = int(sys.argv[3]) if len(sys.argv)>3 else 6
n=0
for _, r in df.iterrows():
    fr = r.frags
    if sel_amine != "any" and sel_amine not in fr: continue
    if sel_core and sel_core != "any" and sel_core not in fr: continue
    if r.kind != "amide" and sel_amine != "any": pass
    rows = np.flatnonzero(ident == r.idx)
    rows = [k for k in rows if mode[k]==1]
    if not rows: continue
    print("==", r.kind, r.formula, fr, r.smiles)
    for k in rows[:maxshow]:
        pk = sorted([(float(a), float(b)) for a,b in zip(mz[k], w[k]) if a>0], key=lambda t:-t[1])
        s = " ".join(f"{a:.3f}:{b**2/ (pk[0][1]**2):.2f}" for a,b in pk[:14])
        print(f"   {inv_lib[int(lib[k])]:<10} {inv_add.get(int(add[k]),'?'):<12} prec {float(prec[k]):.3f} | {s}")
    n+=1
print("n identities", n)


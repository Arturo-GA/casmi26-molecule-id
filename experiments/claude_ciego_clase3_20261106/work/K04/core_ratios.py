import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(d/"identities.parquet")
df = pd.read_pickle(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/bile_conj.pkl")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.asarray(np.load(d/"mode.npy", mmap_mode="r"))
mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r")
pats = {
 "3oxo12OH": "CC(CCC=O)C1CCC2C3CCC4CC(=O)CCC4(C)C3CC([OH])C12C",
 "12oxo3OH": "CC(CCC=O)C1CCC2C3CCC4CC([OH])CCC4(C)C3CC(=O)C12C",
 "7oxo3OH":  "CC(CCC=O)C1CCC2C3C(=O)CC4CC([OH])CCC4(C)C3CCC12C",
 "3oxo7OH":  "CC(CCC=O)C1CCC2C3C([OH])CC4CC(=O)CCC4(C)C3CCC12C",
 "6oxo3OH":  "CC(CCC=O)C1CCC2C3CC(=O)C4CC([OH])CCC4(C)C3CCC12C",
}
pats = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
targets = {"373":373.2737,"337":337.2526,"319":319.2420,"213":213.1638,"309":309.2577,"145":145.1012,"285":285.2213,"229":229.1587,"159":159.1168}
R = collections.defaultdict(lambda: collections.defaultdict(list))
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    cls = [k for k,p in pats.items() if m.HasSubstructMatch(p)]
    if len(cls)!=1: continue
    cl = cls[0]
    for k in [k for k in np.flatnonzero(ident == r.idx) if mode[k]==1]:
        cm = np.asarray(mz[k], float); cw = (np.asarray(w[k], np.float32).astype(float))**2
        j355 = np.flatnonzero(np.abs(cm-355.2632)<0.01)
        if not len(j355): continue
        base = cw[j355].max()
        if base < 0.2*cw.max(): continue
        for t, v in targets.items():
            j = np.flatnonzero(np.abs(cm-v)<0.01)
            R[cl][t].append(cw[j].max()/base if len(j) else 0.0)
ours = {"373":0.0053/0.5614,"337":0.486/0.5614,"319":0.0905/0.5614,"213":0.0825/0.5614,"309":0.0101/0.5614,"145":0.0515/0.5614,"285":0.0267/0.5614,"229":0.0325/0.5614,"159":0.0647/0.5614}
print("ours      ", " ".join(f"{t}:{v:.2f}" for t,v in ours.items()))
for cl, dd in R.items():
    n = len(dd["373"])
    print(f"{cl:10s} n={n:3d}", " ".join(f"{t}:{np.median(v):.2f}" for t,v in dd.items()))

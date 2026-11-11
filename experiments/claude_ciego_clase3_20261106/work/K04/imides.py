import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}; inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.asarray(np.load(d/"mode.npy", mmap_mode="r"))
mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r"); prec = np.asarray(np.load(d/"prec.npy", mmap_mode="r"))
add = np.asarray(np.load(d/"adduct.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
P = {
 "acyl_pyroGlu_imide": "[#6][CX3](=O)N1C(C(=O)[OH1])CCC1=O",
 "acyl_6oxoPip_imide": "[#6][CX3](=O)N1C(C(=O)[OH1])CCCC1=O",
 "acyl_4oxoPip": "[#6][CX3](=O)N1C(C(=O)[OH1])CC(=O)CC1",
 "acyl_4oxoPro": "[#6][CX3](=O)N1C(C(=O)[OH1])CC(=O)C1",
 "acyl_5oxoPip": "[#6][CX3](=O)N1C(C(=O)[OH1])CCC(=O)C1",
}
P = {k: Chem.MolFromSmarts(v) for k,v in P.items()}
hits = {k: [] for k in P}
for i, smi in enumerate(ids.smiles.values):
    if "N" not in smi or "O" not in smi: continue
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    for k, p in P.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
for k, lst in hits.items():
    print("####", k, len(lst))
    for i in lst[:8]:
        r = ids.iloc[i]
        rows = [q for q in np.flatnonzero(ident == i) if mode[q]==1]
        print("==", r.formula, r.smiles, len(rows))
        for q in rows[:2]:
            pk = sorted([(float(a), float(b)) for a,b in zip(mz[q], w[q]) if a>0], key=lambda x:-x[1])
            s = " ".join(f"{a:.3f}:{b**2/(pk[0][1]**2):.2f}" for a,b in pk[:14])
            print(f"   {inv_lib[int(lib[q])]:<10} {inv_add.get(int(add[q]),'?'):<10} prec {float(prec[q]):.3f} | {s}")

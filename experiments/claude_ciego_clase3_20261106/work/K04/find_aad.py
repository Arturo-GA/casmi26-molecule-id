import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}; inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); mode = np.load(d/"mode.npy", mmap_mode="r")
add = np.load(d/"adduct.npy", mmap_mode="r"); lib = np.load(d/"lib.npy", mmap_mode="r")
prec = np.load(d/"prec.npy", mmap_mode="r"); mz = np.load(d/"mz.npy", mmap_mode="r"); w = np.load(d/"w.npy", mmap_mode="r")
patts = {k: Chem.MolFromSmarts(v) for k, v in {
 "acyl_Aad": "[CX3](=O)[NX3][CH1](C(=O)[OH1])CCCC(=O)[OH1]",
 "acyl_Glu5Me": "[CX3](=O)[NX3][CH1](C(=O)[OH1])CCC(=O)O[CH3]",
 "acyl_Glu1Me": "[CX3](=O)[NX3][CH1](C(=O)O[CH3])CCC(=O)[OH1]",
 "acyl_MeGlu": "[CX3](=O)[NX3][CH1](C(=O)[OH1])[CH1,CH2][CH1,CH2]C(=O)[OH1]",
 "acyl_oxoPip": "[CX3](=O)N1C(C(=O)[OH1])CC(=O)CC1",
 "acyl_NMeGlu": "[CX3](=O)N([CH3])[CH1](C(=O)[OH1])CCC(=O)[OH1]",
 "any_C6H9NO3_ion_src": "[CX3](=O)[NX3][CH1](C(=O)[OH1])CC(=O)C",
}.items()}
want = sys.argv[1:] if len(sys.argv)>1 else list(patts)
hits = {k: [] for k in want}
for i, smi in enumerate(ids.smiles.values):
    if "N" not in smi: continue
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    for k in want:
        if m.HasSubstructMatch(patts[k]): hits[k].append(i)
for k, lst in hits.items():
    print("####", k, len(lst))
    for i in lst[:12]:
        r = ids.iloc[i]
        rows = [q for q in np.flatnonzero(ident == i) if mode[q]==1]
        print("==", r.formula, r.smiles, "npos", len(rows))
        for q in rows[:3]:
            pk = sorted([(float(a), float(b)) for a,b in zip(mz[q], w[q]) if a>0], key=lambda t:-t[1])
            s = " ".join(f"{a:.3f}:{b**2/(pk[0][1]**2):.2f}" for a,b in pk[:14])
            print(f"   {inv_lib[int(lib[q])]:<10} {inv_add.get(int(add[q]),'?'):<12} prec {float(prec[q]):.3f} | {s}")

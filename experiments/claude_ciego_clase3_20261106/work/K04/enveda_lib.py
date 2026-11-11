import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
libs = man["libs"]
ster = Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2")
for ln in ["enveda-180", "enveda-np-examples"]:
    code = libs[ln]
    idx = np.unique(ident[lib == code])
    print(ln, "identities", len(idx))
    n=0; amines = collections.Counter()
    for i in idx:
        smi = ids.smiles.values[i]
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        if m.HasSubstructMatch(ster):
            n+=1
            if n<=40: print("   ", ids.formula.values[i], smi)
    print("  steroid-containing:", n)
    # also any containing 6-oxopipecolic or 4-oxopipecolic N-acyl motif
    pats = {"oxoPip_any": Chem.MolFromSmarts("O=C(O)C1CC~C~CN1C=O"), "Aad_acyl": Chem.MolFromSmarts("C(=O)NC(CCCC(=O)O)C(=O)O")}
    for pn, p in pats.items():
        hits = [ids.smiles.values[i] for i in idx if (lambda mm: mm is not None and mm.HasSubstructMatch(p))(Chem.MolFromSmiles(ids.smiles.values[i]))]
        print("  ", pn, len(hits), hits[:8])

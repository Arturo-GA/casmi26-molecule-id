import json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text()); inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
H = 1.007276
for lo, hi, lab in [(532.3879-H-0.01, 532.3879-H+0.01, "mono 532.388 [M+H]+"), (533.3912-H-0.01, 533.3912-H+0.01, "533.391 [M+H]+"), (533.4500-H-0.01, 533.4500-H+0.01, "533.450 [M+H]+"), (533.3912-18.0338-0.01, 533.3912-18.0338+0.01, "533.391 [M+NH4]+"), (533.4500-18.0338-0.01, 533.4500-18.0338+0.01, "533.450 [M+NH4]+")]:
    sel = ids[(ids.mono_mass > lo) & (ids.mono_mass < hi)]
    print("==", lab, len(sel))
    for i, r in sel.head(30).iterrows():
        libs = sorted(set(inv_lib[int(x)] for x in lib[ident == i]))
        print("   ", f"{r.mono_mass:.4f}", r.formula, libs, r.smiles)

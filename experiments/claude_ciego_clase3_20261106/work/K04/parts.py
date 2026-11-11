import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
inv_add = {v:k for k,v in man["adducts"].items()}; inv_lib = {v:k for k,v in man["libs"].items()}
ids = pd.read_parquet(d/"identities.parquet")
df = pd.read_pickle(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/bile_conj.pkl")
# list all distinct non-steroid parts (alcohols for esters, amines for amides) in bile-acid conjugates, with N
parts = collections.Counter()
for _, r in df.iterrows():
    for f in r.frags:
        if not (f.startswith("C24") or f.startswith("C25") or f.startswith("C26") or f.startswith("C23")):
            parts[(r.kind, f)] += 1
print("ESTER alcohol parts with N:", sorted([(k[1], c) for k, c in parts.items() if k[0]=="ester" and "N" in k[1]]))
print("AMIDE amine parts:", sorted([(k[1], c) for k, c in parts.items() if k[0]=="amide"]))
# succinimide-type
p = Chem.MolFromSmarts("C(=O)OCCN1C(=O)CCC1=O")
print("hydroxyethylsuccinimide esters in train:", [s for s in ids.smiles.values if "N1C(=O)CCC1=O" in s and Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(p)][:10])

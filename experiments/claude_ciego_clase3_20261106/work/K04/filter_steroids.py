import csv, sys
from rdkit import Chem
p = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/pubchem_C30H45NO6.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))
print(len(rows), list(rows[0].keys()))
ster = Chem.MolFromSmarts("C1CCC2C(C1)CCC1C2CCC2CCCC12")
for r in rows:
    smi = r.get("smiles") or r.get("SMILES") or ""
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    if m.HasSubstructMatch(ster):
        print(r.get("cid"), r.get("frag"), r.get("patents", r.get("pat")), smi)

import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(d/"identities.parquet")
# cholane-type side chain amide on steroid
ster = Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2")
amide = Chem.MolFromSmarts("[CH3][CH1]([CH2][CH2][CX3](=O)[NX3])")
ester = Chem.MolFromSmarts("[CH3][CH1]([CH2][CH2][CX3](=O)[OX2][#6])")
rx_amide = Chem.MolFromSmarts("[CH2][CX3](=O)!@[NX3]")
out = []
for i, r in ids.iterrows():
    f = r.formula
    if not f.startswith("C"): continue
    try:
        nC = int(f[1:f.index("H")])
    except Exception:
        continue
    if nC < 24 or nC > 40: continue
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(ster): continue
    kind = None
    if m.HasSubstructMatch(amide): kind = "amide"
    elif m.HasSubstructMatch(ester): kind = "ester"
    else: continue
    # split amide/ester bond at C24
    patt = Chem.MolFromSmarts("[CH3][CH1]([CH2][CH2][CX3](=O)!@[N,O;X2,X3])")
    mt = m.GetSubstructMatch(patt)
    if not mt: continue
    c24, het = mt[4], mt[6]
    b = m.GetBondBetweenAtoms(c24, het)
    fr = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
    frags = Chem.GetMolFrags(fr, asMols=True, sanitizeFrags=False)
    fs = []
    for x in frags:
        try:
            Chem.SanitizeMol(x)
        except Exception:
            pass
        fs.append(D.CalcMolFormula(x))
    out.append((i, kind, r.formula, fs, r.smiles))
print(len(out))
df = pd.DataFrame(out, columns=["idx","kind","formula","frags","smiles"])
df.to_pickle(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K04/bile_conj.pkl")
cnt = collections.Counter(df.kind)
print(cnt)
# amine/alcohol parts (the fragment that is not the steroid, smaller)
parts = collections.Counter()
for fsx in df.frags:
    small = min(fsx, key=lambda s: len(s))
    parts[tuple(sorted(fsx))] += 0
for _, r in df.iterrows():
    fsx = r.frags
    # determine steroid fragment = the one with >=24 C? fragment formulas lack H for cut bond
    parts[r.kind] += 1
print(parts)

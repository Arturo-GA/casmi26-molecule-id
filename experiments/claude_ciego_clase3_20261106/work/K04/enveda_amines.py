import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/"manifest.json").read_text())
ids = pd.read_parquet(d/"identities.parquet")
ident = np.asarray(np.load(d/"ident.npy", mmap_mode="r")); lib = np.asarray(np.load(d/"lib.npy", mmap_mode="r"))
idx = np.unique(ident[lib == man["libs"]["enveda-180"]])
amide = Chem.MolFromSmarts("[#6][CX3](=O)!@[NX3]")  # simple amide (not imide/urea on N side)
cnt = collections.Counter(); ex = {}
for i in idx:
    m = Chem.MolFromSmiles(ids.smiles.values[i])
    if m is None: continue
    for mt in m.GetSubstructMatches(amide):
        c, n = mt[1], mt[3]
        b = m.GetBondBetweenAtoms(c, n)
        fr = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(1,1)])
        for f in Chem.GetMolFrags(fr, asMols=True, sanitizeFrags=False):
            # the amine side contains the N with dummy attached
            if any(a.GetAtomicNum()==7 and any(nb.GetAtomicNum()==0 for nb in a.GetNeighbors()) for a in f.GetAtoms()):
                fm = Chem.RWMol(f)
                for a in list(fm.GetAtoms()):
                    if a.GetAtomicNum()==0: a.SetAtomicNum(1)
                try:
                    mm = Chem.RemoveHs(fm.GetMol(), sanitize=False); Chem.SanitizeMol(mm)
                    s = Chem.MolToSmiles(mm); fmla = D.CalcMolFormula(mm)
                except Exception:
                    continue
                cnt[(fmla, s)] += 1
tot = collections.Counter()
for (fm, s), c in cnt.items(): tot[fm] += c
print("amine parts with C6H9NO3:", [(s, c) for (fm, s), c in cnt.items() if fm == "C6H9NO3"])
print("amine parts with C6H11NO4:", [(s, c) for (fm, s), c in cnt.items() if fm == "C6H11NO4"])
print("amine parts with C6H11NO2 (pipecolic etc):", sorted([(c, s) for (fm, s), c in cnt.items() if fm == "C6H11NO2"], reverse=True)[:10])
cyc = [(c, s, fm) for (fm, s), c in cnt.items() if "C(=O)O" in s and c >= 30]
cyc.sort(reverse=True)
print("most common amine parts bearing COOH:")
for c, s, fm in cyc[:40]: print("  ", c, fm, s)


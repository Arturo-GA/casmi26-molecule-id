import sys, json, pickle
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
man = json.loads(open(T + "/manifest.json").read())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(T + "/ident.npy", mmap_mode='r'))
prec = np.load(T + "/prec.npy", mmap_mode='r'); add = np.load(T + "/adduct.npy", mmap_mode='r')
lib = np.load(T + "/lib.npy", mmap_mode='r'); mz = np.load(T + "/mz.npy", mmap_mode='r'); w = np.load(T + "/w.npy", mmap_mode='r')
pats = {
 'alpha_OH_amide_arylethyl': Chem.MolFromSmarts('[CX4][CH1]([OH1])C(=O)[NH1][CH2][CH2]c'),
 'beta_OH_amide_arylethyl': Chem.MolFromSmarts('[OH1][CX4][CH2]C(=O)[NH1][CH2][CH2]c'),
 'alpha_OH_amide_any': Chem.MolFromSmarts('[CH3][CH1]([OH1])C(=O)[NH1][CH2]'),
}
H = 1.007276
res = []
for i, r in ids.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None: continue
    for k, p in pats.items():
        if m.HasSubstructMatch(p):
            res.append((k, i, r))
print(len(res))
for k, i, r in res:
    mh = r.mono_mass + H
    marks = {'-HCOOH': mh - 46.00548, '-H2O': mh - 18.01056, '-NH3': mh - 17.02655, '-C2H6O': mh - 46.04186, '-CH3CHO': mh - 44.02621}
    sp = np.flatnonzero(ident == i)
    for s in sp:
        if inv_add.get(int(add[s])) != '[M+H]+': continue
        mm = np.asarray(mz[s], float); ww = np.asarray(w[s], float); ok = mm > 0
        mm, ww = mm[ok], ww[ok]; inten = ww**2; inten /= inten.max()
        found = []
        for nm, v in marks.items():
            j = np.flatnonzero(np.abs(mm - v) < 0.01)
            if len(j): found.append(f"{nm}:{inten[j].max():.2f}")
        o = np.argsort(-inten)[:6]
        top = ' '.join(f"{mm[j]:.3f}:{inten[j]:.2f}" for j in o)
        print(f"{k[:12]} {r.smiles[:60]:<60} {inv_lib.get(int(lib[s]))[:6]} | {' '.join(found)} | {top}")

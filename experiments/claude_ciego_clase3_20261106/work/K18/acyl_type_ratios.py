"""Empirical check: in N-acyl alpha-amino acid ESTER amides (train, [M+H]+),
how do y1/a, [acylNH3]+/a, acylium/a, immonium/a depend on acyl type
(alpha-H aliphatic vs. conjugated/aromatic vs. quaternary)?  Reads only tools/analog_index."""
import json, collections
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
RDLogger.DisableLog('rdApp.*')

D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(D / 'ident.npy', mmap_mode='r'))
adduct = np.asarray(np.load(D / 'adduct.npy', mmap_mode='r'))
lib = np.load(D / 'lib.npy', mmap_mode='r')
MZ = np.load(D / 'mz.npy', mmap_mode='r')
W = np.load(D / 'w.npy', mmap_mode='r')
PROTON = 1.007276; E = 0.000549
H = 1.007825; NH3 = 17.026549

patt = Chem.MolFromSmarts('[CX3;!R:1](=O)[NX3H1:2][CX4;!R:3]C(=O)O[CX4:4]')
rows = []
for i, (smi, mm) in enumerate(zip(ids.smiles, ids.mono_mass)):
    if mm > 550 or 'N' not in smi:
        continue
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    ms = m.GetSubstructMatches(patt)
    if len(ms) != 1:
        continue
    c, o, n, ca, cc, oo, oe, alk = ms[0]
    # ester alkyl must be methyl or ethyl
    alk_atom = m.GetAtomWithIdx(alk)
    if alk_atom.GetTotalNumHs() == 3:
        hcoor = 60.021129  # HCOOMe
    elif alk_atom.GetTotalNumHs() == 2 and any(nb.GetTotalNumHs() == 3 and nb.GetIdx() != oe for nb in alk_atom.GetNeighbors()):
        hcoor = 74.036779  # HCOOEt
    else:
        continue
    # acyl alpha carbon
    alpha = [nb for nb in m.GetAtomWithIdx(c).GetNeighbors() if nb.GetIdx() not in (o, n)]
    if len(alpha) != 1:
        continue
    al = alpha[0]
    if al.GetIsAromatic() or al.GetHybridization() != Chem.HybridizationType.SP3:
        atype = 'conj'
    elif al.GetTotalNumHs() == 0:
        atype = 'quat'
    else:
        atype = 'alphaH'
    if al.GetSymbol() != 'C':
        atype = 'hetero'
    # fragments
    b = m.GetBondBetweenAtoms(c, n)
    fr = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
    amap = Chem.GetMolFrags(fr, asMols=False, sanitizeFrags=False)
    parts = Chem.GetMolFrags(fr, asMols=True, sanitizeFrags=False)
    acyl_m = amine_m = None
    for p, atoms in zip(parts, amap):
        p.UpdatePropertyCache(strict=False)
        if c in atoms:
            acyl_m = p
        else:
            amine_m = p
    try:
        acyl_ald = CalcExactMolWt(acyl_m)      # R-CHO (H filled)
        amine = CalcExactMolWt(amine_m)        # H2N-R'
    except Exception:
        continue
    mh = mm + PROTON
    a = mh - hcoor
    y1 = amine + PROTON
    acylium = acyl_ald - H - E
    acylnh3 = acyl_ald - H + NH3 - E
    imm = y1 - hcoor
    rows.append((i, atype, mh, a, y1, acylium, acylnh3, imm))

print(len(rows), 'single-match amino ester amides')
sel = np.isin(ident, np.array([r[0] for r in rows])) & (adduct == 0)
by = collections.defaultdict(list)
for r in np.flatnonzero(sel):
    by[int(ident[r])].append(r)

def rel(mz, w, t, tol=0.006):
    k = np.abs(mz - t) <= tol
    return float(w[k].max()) if k.any() else 0.0

recs = []
for i, atype, mh, a, y1, acylium, acylnh3, imm in rows:
    for row in by.get(i, []):
        mz = np.asarray(MZ[row], float); w = np.asarray(W[row], float) ** 2
        k = mz > 0; mz, w = mz[k], w[k]
        if not len(w):
            continue
        w = w / w.max()
        ra = rel(mz, w, a)
        if ra < 0.5:          # only spectra where the a-ion is strong (like K18, a = base)
            continue
        recs.append(dict(i=i, atype=atype, lib=inv_lib.get(int(lib[row])), a=ra, y1=rel(mz, w, y1),
                         acylNH3=rel(mz, w, acylnh3), acylium=rel(mz, w, acylium), imm=rel(mz, w, imm),
                         b=rel(mz, w, mh - (hcoor - 27.994915)), smiles=ids.smiles.iloc[i]))
df = pd.DataFrame(recs)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(df.groupby('atype')[['a', 'y1', 'acylNH3', 'acylium', 'imm', 'b']].agg(['median', lambda s: (s >= 0.03).mean()]).round(2))
print(df.groupby('atype').size())
for t in ['alphaH', 'conj', 'quat']:
    print('\n---', t)
    print(df[df.atype == t].sort_values('y1').to_string(max_rows=60))

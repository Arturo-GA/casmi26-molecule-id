"""Train analog-index check: N-acylureas R-C(=O)-N(R1)-C(=O)-N(R2)R3 ([M+H]+ spectra). For each, compute expected
ions: [M+H - RCOOH]+ (carbodiimide), [M+H - RCH=C=O]+ (ketene loss, if alpha-H), acylium RCO+, and report intensities."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
pat = Chem.MolFromSmarts('[#6][CX3](=O)[NX3]([CX4])[CX3](=O)[NX3;H1][CX4]')
H = 1.00782503223; PROTON = 1.00727646688
cand = ids[(ids.mono_mass < 700) & ids.smiles.str.contains('C(=O)N', regex=False, na=False)]
info = {}
for i, s in zip(cand.index, cand.smiles):
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    mt = m.GetSubstructMatches(pat)
    if not mt:
        continue
    mt = [t for t in mt if not m.GetBondBetweenAtoms(t[1], t[3]).IsInRing() and not m.GetBondBetweenAtoms(t[3], t[4]).IsInRing()]
    if not mt:
        continue
    r, c, n, c2 = mt[0][0], mt[0][1], mt[0][3], mt[0][4]
    # acid = R-C(=O)OH: fragment on bond c-n
    b = m.GetBondBetweenAtoms(c, n).GetIdx()
    fr = Chem.FragmentOnBonds(m, [b], addDummies=False)
    frags = Chem.GetMolFrags(fr, asMols=True, sanitizeFrags=False)
    amap = Chem.GetMolFrags(fr)
    acyl = [f for f, idx in zip(frags, amap) if c in idx][0]
    try:
        Chem.SanitizeMol(acyl)
    except Exception:
        continue
    acyl_mass = D.CalcExactMolWt(acyl)  # R-C=O with implicit H added on C? compute formula-based
    # RCOOH = acyl fragment (as R-CHO after H fill) + O ; FragmentOnBonds without dummies fills H -> R-CH=O
    rcooh = acyl_mass + 15.99491461957
    alpha_h = any(nb.GetTotalNumHs() > 0 for nb in m.GetAtomWithIdx(r).GetNeighbors() if False) or m.GetAtomWithIdx(r).GetTotalNumHs() > 0
    mono = D.CalcExactMolWt(m)
    info[i] = dict(smiles=s, mh=mono + PROTON, rcooh=rcooh, acylium=acyl_mass - H, alpha=alpha_h)
print(len(info), 'N-acylureas')
ident = np.asarray(np.load(IDX / 'ident.npy', mmap_mode='r')); add = np.asarray(np.load(IDX / 'adduct.npy', mmap_mode='r'))
prec = np.load(IDX / 'prec.npy', mmap_mode='r'); lib = np.load(IDX / 'lib.npy', mmap_mode='r')
mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
rows = np.flatnonzero(np.isin(ident, list(info)) & (add == man['adducts']['[M+H]+']))
seen = {}
for r in rows:
    i = int(ident[r]); d = info[i]
    pk = [(float(x), float(y) ** 2) for x, y in zip(mz[r], w[r]) if x > 0]
    if not pk:
        continue
    mx = max(p[1] for p in pk)
    def get(v):
        q = [p[1] / mx for p in pk if abs(p[0] - v) < 0.01]
        return max(q) if q else 0.0
    carbo = get(d['mh'] - d['rcooh'])
    acylium = get(d['acylium'] - 0.000548579909065)
    seen.setdefault(i, []).append((carbo, acylium, inv_lib.get(int(lib[r])), ' '.join(f'{x:.3f}:{y / mx:.2f}' for x, y in sorted(pk, key=lambda t: -t[1])[:6])))
for i, v in list(seen.items())[:40]:
    d = info[i]
    print(f"--- {d['smiles']}  MH {d['mh']:.3f} carbodiimide {d['mh'] - d['rcooh']:.3f} acylium {d['acylium']:.3f} alphaH={d['alpha']}")
    for carbo, acy, lb, top in v[:4]:
        print(f'      {lb} carbodiimide:{carbo:.2f} acylium:{acy:.2f}   {top}')

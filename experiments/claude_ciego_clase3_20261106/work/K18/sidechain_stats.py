"""Side-chain loss statistics for N-acyl C6 amino acid residues (Leu/Ile/Nle/tLeu/aMeVal/Deg) in train analog index.
For each [M+H]+ spectrum of a matching identity (C-terminal free acid or methyl/ethyl ester),
compute a-ion = MH+ - HCOOR and report relative intensity of peaks at:
  MH-C2H4, MH-C3H6, MH-C4H8, a, a-C2H4, a-C3H6, a-C4H8, 86.0964, 69.0699
(only top-16 peaks are stored in the index, so absence means < ~1-2% or crowded out).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')

D = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(D / 'ident.npy', mmap_mode='r'))
adduct = np.asarray(np.load(D / 'adduct.npy', mmap_mode='r'))
lib = np.load(D / 'lib.npy', mmap_mode='r')
prec = np.load(D / 'prec.npy', mmap_mode='r')
MZ = np.load(D / 'mz.npy', mmap_mode='r')
W = np.load(D / 'w.npy', mmap_mode='r')

H = 1.007825; C2H4 = 28.0313; C3H6 = 42.04695; C4H8 = 56.0626
HCOOH = 46.00548; HCOOMe = 60.02113; HCOOEt = 74.03678

# residue patterns: N-acyl (amide N-H), alpha carbon, side chain; C-terminus captured separately
RES = {
    'Leu': '[CX3](=O)[NX3H1][CH1;!R]([CH2;!R][CH1;!R]([CH3])[CH3])C(=O)[OX2]',
    'Ile': '[CX3](=O)[NX3H1][CH1;!R]([CH1;!R]([CH3])[CH2;!R][CH3])C(=O)[OX2]',
    'Nle': '[CX3](=O)[NX3H1][CH1;!R]([CH2;!R][CH2;!R][CH2;!R][CH3])C(=O)[OX2]',
    'tLeu': '[CX3](=O)[NX3H1][CH1;!R](C([CH3])([CH3])[CH3])C(=O)[OX2]',
    'aMeVal': '[CX3](=O)[NX3H1][CX4;!R]([CH3])([CH1;!R]([CH3])[CH3])C(=O)[OX2]',
    'Deg': '[CX3](=O)[NX3H1][CX4;!R]([CH2;!R][CH3])([CH2;!R][CH3])C(=O)[OX2]',
    'Val': '[CX3](=O)[NX3H1][CH1;!R]([CH1;!R]([CH3])[CH3])C(=O)[OX2]',
}
CTERM = {'acid': ('C(=O)[OX2H1]', HCOOH), 'OMe': ('C(=O)O[CH3]', HCOOMe), 'OEt': ('C(=O)O[CH2][CH3]', HCOOEt)}

def rel(mz, w, target, tol=0.006):
    m = np.abs(mz - target) <= tol
    return float(w[m].max()) if m.any() else 0.0

rows_out = []
pats = {k: Chem.MolFromSmarts(v) for k, v in RES.items()}
cts = {k: (Chem.MolFromSmarts(v[0]), v[1]) for k, v in CTERM.items()}
for i, (smi, mm) in enumerate(zip(ids.smiles, ids.mono_mass)):
    if mm > 600 or 'N' not in smi or 'O' not in smi:
        continue
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    for rname, p in pats.items():
        hits = m.GetSubstructMatches(p)
        if not hits:
            continue
        # C-terminus attached to this residue's carboxyl carbon
        for cname, (cp, loss) in cts.items():
            ch = m.GetSubstructMatches(cp)
            if not ch:
                continue
            carb_atoms = {h[0] for h in ch}
            ok = any(hh[-3] in carb_atoms for hh in hits)
            if not ok:
                continue
            rows_out.append((i, rname, cname, loss))
            break

print(f'{len(rows_out)} matching identity/residue rows')
sel_ids = np.array([r[0] for r in rows_out])
mask = np.isin(ident, sel_ids) & (adduct == 0)
spec_rows = np.flatnonzero(mask)
by = {}
for r in spec_rows:
    by.setdefault(int(ident[r]), []).append(r)

summary = {}
for i, rname, cname, loss in rows_out:
    r = ids.iloc[i]
    mh = r.mono_mass + 1.007276
    a = mh - loss
    for row in by.get(i, [])[:4]:
        mz = np.asarray(MZ[row], float); w = np.asarray(W[row], float) ** 2
        k = mz > 0; mz, w = mz[k], w[k]
        if not len(w):
            continue
        w = w / w.max()
        feats = dict(MH_C2H4=rel(mz, w, mh - C2H4), MH_C3H6=rel(mz, w, mh - C3H6), MH_C4H8=rel(mz, w, mh - C4H8),
                     a=rel(mz, w, a), a_C2H4=rel(mz, w, a - C2H4), a_C3H6=rel(mz, w, a - C3H6), a_C4H8=rel(mz, w, a - C4H8),
                     i86=rel(mz, w, 86.0964), i69=rel(mz, w, 69.0699), i44=rel(mz, w, 44.0495), i72=rel(mz, w, 72.0808))
        key = (rname, cname)
        summary.setdefault(key, []).append(feats)
        print(f"{rname:6s} {cname:4s} {inv_lib.get(int(lib[row]))[:10]:10s} {r.smiles[:70]:70s} " +
              ' '.join(f'{k}={v:.2f}' for k, v in feats.items()))

print('\n=== summary: fraction of spectra with feature >= 0.02, and median when present')
for key, L in sorted(summary.items()):
    df = pd.DataFrame(L)
    s = ' '.join(f"{c}:{(df[c] >= 0.02).mean():.2f}" for c in df.columns)
    print(f'{key[0]:6s} {key[1]:4s} n={len(df):3d} {s}')

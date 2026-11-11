import sys, re
import numpy as np
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
X = ct._analog_index()
ids = X['ids']
print(ids.columns.tolist(), len(ids))
pats = {
 'phenethyl_NH_hetaryl': Chem.MolFromSmarts('[a][NX3;H1][CH2][CH2]c1[cH][cH][cH][cH][cH]1'),
 'pMeBenzyl_NH_hetaryl': Chem.MolFromSmarts('[a][NX3;H1][CH2]c1[cH][cH]c([CH3])[cH][cH]1'),
 'mMeBenzyl_NH_hetaryl': Chem.MolFromSmarts('[a][NX3;H1][CH2]c1[cH]c([CH3])[cH][cH][cH]1'),
 'oMeBenzyl_NH_hetaryl': Chem.MolFromSmarts('[a][NX3;H1][CH2]c1c([CH3])[cH][cH][cH][cH]1'),
 '1PhEthyl_NH_hetaryl': Chem.MolFromSmarts('[a][NX3;H1][CH1]([CH3])c1[cH][cH][cH][cH][cH]1'),
}
smi = ids.smiles.astype(str).tolist()
pre = [i for i, s in enumerate(smi) if ('c1ccccc1' in s or 'ccccc' in s or 'c1ccc' in s) and 'N' in s and ('CC' in s or 'C(C)' in s)]
print('prefilter', len(pre))
groups = {k: [] for k in pats}
for i in pre:
    m = Chem.MolFromSmiles(smi[i])
    if m is None: continue
    # require exactly one C8H9-type group type and no other easy cation formers is too strict; keep simple
    for k, p in pats.items():
        if m.HasSubstructMatch(p):
            groups[k].append(i)
for k, v in groups.items(): print(k, len(v))
ident = np.asarray(X['ident']); mode = np.asarray(X['mode']); prec = np.asarray(X['prec'])
addc = X['man']['adducts'].get('[M+H]+')
add = np.asarray(X['adduct'])
rows_by_ident = {}
sel = np.flatnonzero((mode == 1) & (add == addc))
for r in sel:
    rows_by_ident.setdefault(int(ident[r]), []).append(r)
mz = X['mz']; w = X['w']
def stat(k, idxs):
    n = 0; c = {'105': 0, 'M-C8H8': 0, 'M-C7H8': 0, 'M-C6H6': 0, 'M-C7H7rad': 0}
    ints = {kk: [] for kk in c}
    for i in idxs:
        for r in rows_by_ident.get(i, []):
            p = float(prec[r]); m_ = np.asarray(mz[r]); ww = np.asarray(w[r])
            tg = {'105': 105.0699, 'M-C8H8': p - 104.0626, 'M-C7H8': p - 92.0626, 'M-C6H6': p - 78.0470, 'M-C7H7rad': p - 91.0548}
            n += 1
            for kk, t in tg.items():
                hit = np.abs(m_ - t) <= 0.005
                if hit.any():
                    c[kk] += 1; ints[kk].append(float(ww[hit].max()))
    print(f"{k}: spectra {n}; frac with peak: " + ', '.join(f"{kk} {c[kk]/max(n,1):.2f}" for kk in c))
for k, v in groups.items():
    stat(k, v)

print('--- joint & per-compound ---')
for k, v in groups.items():
    nj = 0; n = 0
    for i in v:
        fl = []
        for r in rows_by_ident.get(i, []):
            p = float(prec[r]); m_ = np.asarray(mz[r])
            a = (np.abs(m_ - (p - 104.0626)) <= 0.005).any(); b = (np.abs(m_ - (p - 92.0626)) <= 0.005).any(); c_ = (np.abs(m_ - (p - 91.0548)) <= 0.005).any()
            n += 1; nj += int(a and b)
            fl.append(f"{int(a)}{int(b)}{int(c_)}")
        if fl: print(f"  {k} {smi[i]} {' '.join(fl)}")
    print(k, 'joint styrene&toluene', nj, '/', n)

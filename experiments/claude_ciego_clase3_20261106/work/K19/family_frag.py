# For train 3-N-aa-7-OH-cholanoyl-Gly family: check which pathway dominates in [M+H]+ spectra
import json, collections
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
man = json.loads((D/'manifest.json').read_text())
ident = np.asarray(np.load(D/'ident.npy', mmap_mode='r'))
prec = np.load(D/'prec.npy', mmap_mode='r'); add = np.load(D/'adduct.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
T = Chem.MolFromSmarts('[C:1]1[C:2][C:3][C:4][C:5]2[C:6][C:7][C:8]3[C:9]([C:10]12[CH3:19])[C:11][C:12][C:13]4([CH3:18])[C:14]3[C:15][C:16][C:17]4[C:20]([CH3:21])[C:22][C:23][C:24](=O)NCC(=O)[OH]')
idx = {a.GetAtomMapNum(): i for i, a in enumerate(T.GetAtoms()) if a.GetAtomMapNum()}
H = 1.007276
res = []
for i, r in ids.iterrows():
    s = r.smiles
    if 'N' not in s or len(s) > 220: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    mt = m.GetSubstructMatch(T)
    if not mt: continue
    c3 = m.GetAtomWithIdx(mt[idx[3]]); c7 = m.GetAtomWithIdx(mt[idx[7]])
    nN = [nb for nb in c3.GetNeighbors() if nb.GetSymbol() == 'N']
    oh7 = [nb for nb in c7.GetNeighbors() if nb.GetSymbol() == 'O']
    if not nN or not oh7: continue
    # other C ring positions must not have O (only 7-OH)
    # amine substituent mass: break C3-N bond -> neutral amine = substituent + H
    em = Chem.RWMol(m)
    em.RemoveBond(c3.GetIdx(), nN[0].GetIdx())
    frags = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False)
    amine = None
    for f in frags:
        if f.GetNumAtoms() < 25:
            f.UpdatePropertyCache(strict=False); Chem.SanitizeMol(f); amine = ExactMolWt(Chem.MolFromSmiles(Chem.MolToSmiles(f)))
    MH = ExactMolWt(m) + H
    rows = np.flatnonzero(ident == i)
    for row in rows:
        if int(add[row]) != man['adducts']['[M+H]+']: continue
        pk = [(float(a), float(b)**2) for a, b in zip(mz[row], w[row]) if a > 0]
        mx = max(b for _, b in pk)
        def I(t, tol=0.01):
            v = [b for a, b in pk if abs(a - t) <= tol]
            return max(v)/mx if v else 0.0
        res.append((r.formula, s[:90], round(prec[row], 3),
                    I(MH - 75.0320 - 18.0106), I(MH - 75.0320), I(MH - amine - 18.0106), I(amine + H), I(76.0393)))
print('formula | smiles | prec | I[M+H-Gly-H2O] | I[M+H-Gly] | I[M+H-amine-H2O] | I[amine+H] | I[Gly+H]')
for x in res:
    print(x[0], '%.3f' % x[2], ' '.join('%.2f' % v for v in x[3:]), x[1])
print('n spectra', len(res))
arr = np.array([x[3:] for x in res])
print('mean', arr.mean(0).round(3), 'frac>0.3', (arr > 0.3).mean(0).round(3))

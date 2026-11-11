import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
ids = pd.read_parquet(d/'identities.parquet')
mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); ident = np.load(d/'ident.npy')
mz = np.load(d/'mz.npy'); w = np.load(d/'w.npy').astype(np.float32)
mh = man['adducts']['[M+H]+']
def pw(t, tol=0.004):
    m = np.abs(mz - t) <= tol
    return (np.where(m, w, 0).max(axis=1))**2
I = {k: pw(v) for k, v in dict(i105=105.0699, i134=134.0964, i103=103.0542, i79=79.0542, i77=77.0386, i119=119.0730, i132=132.0808, i117=117.0699, i91=91.0542).items()}
sel = np.flatnonzero((mode == 1) & (add == mh) & (I['i105'] >= 0.1))
cls = {
 'phenethylN(any)': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3]',
 'amethylbenzylN': '[cH]1[cH][cH][cH][cH]c1[CH]([CH3])[NX3]',
 'p_methylbenzylN': '[CH3]c1[cH][cH]c([CH2][NX3])[cH][cH]1',
 'o_methylbenzylN': '[CH3]c1[cH][cH][cH][cH]c1[CH2][NX3]',
 'm_methylbenzylN': '[CH3]c1[cH][cH][cH]c([CH2][NX3])[cH]1',
 'THIQ': 'c12[cH][cH][cH][cH]c1CCNC2',
 'xylyl26_aniline': '[CH3]c1cccc([CH3])c1[NX3]',
 'xylyl23_aniline': '[CH3]c1c([CH3])cccc1[NX3]',
}
cls = {k: Chem.MolFromSmarts(v) for k, v in cls.items()}
cache = {}; res = {k: [] for k in cls}
for r in sel:
    i = int(ident[r])
    if i not in cache:
        m = Chem.MolFromSmiles(ids.iloc[i].smiles)
        cache[i] = [k for k, p in cls.items() if m is not None and m.HasSubstructMatch(p)]
    for k in cache[i]:
        res[k].append([I[x][r] for x in I])
q = np.array([0.45, 0.168, 0.0017, 0.0007, 0.0008, 0.0004, 0.0007, 0.0024, 0.0])
def show(name, a):
    f = lambda num, den: np.median((a[:, num] + 1e-4) / (a[:, den] + 1e-4))
    print(f'{name:18s} n {len(a):4d} | 103/79 {f(2,3):5.2f} | (103+79+77)/105 {np.median((a[:,2]+a[:,3]+a[:,4])/a[:,0]):.3f} | 119/105 {np.median(a[:,5]/a[:,0]):.3f} | 132/105 {np.median(a[:,6]/a[:,0]):.3f} | 117/105 {np.median(a[:,7]/a[:,0]):.3f} | 91/105 {np.median(a[:,8]/a[:,0]):.3f}')
show('QUERY K25', q[None, :])
for k, v in res.items():
    if v: show(k, np.array(v))

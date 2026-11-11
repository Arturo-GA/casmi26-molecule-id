import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); ident = np.load(d/'ident.npy'); lib = np.load(d/'lib.npy')
mz = np.load(d/'mz.npy'); w = np.load(d/'w.npy').astype(np.float32)
mh = man['adducts']['[M+H]+']
def pw(t, tol=0.004):
    m = np.abs(mz - t) <= tol
    return (np.where(m, w, 0).max(axis=1))**2
I105, I134, I117, I91, I122, I132 = pw(105.0699), pw(134.0964), pw(117.0699), pw(91.0542), pw(122.0964), pw(132.0808)
sel = np.flatnonzero((mode == 1) & (add == mh) & (I105 >= 0.05) & (I134 >= 0.05))
cls = {
 'phenethylN': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3;!$(N-c);!$(N-C=O)]',
 'phenethylN_amide': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3]C=O',
 'amethylbenzylN': '[cH]1[cH][cH][cH][cH]c1[CH]([CH3])[NX3]',
 'methylbenzylN': '[CH3]c1[cH][cH][cH][cH]c1[CH2][NX3]',
 'p_methylbenzylN': '[CH3]c1[cH][cH]c([CH2][NX3])[cH][cH]1',
 'THIQ': 'c12[cH][cH][cH][cH]c1CCNC2',
 'xylyl_aniline': '[CH3]c1cccc([CH3])c1[NX3]',
 'xylyl23_aniline': '[CH3]c1c([CH3])cccc1[NX3]',
}
cls = {k: Chem.MolFromSmarts(v) for k, v in cls.items()}
cache = {}
res = {k: [] for k in cls}
for r in sel:
    i = int(ident[r])
    if i not in cache:
        m = Chem.MolFromSmiles(ids.iloc[i].smiles)
        cache[i] = [k for k, p in cls.items() if m is not None and m.HasSubstructMatch(p)]
    for k in cache[i]:
        res[k].append((i, I105[r], I134[r], I117[r], I91[r], I122[r], I132[r]))
print('query K25: 105/134 = 2.69, 117/105 = 0.0054, 91 = 0')
for k, v in res.items():
    if not v: print(k, 0); continue
    a = np.array([x[1:] for x in v])
    nid = len(set(x[0] for x in v))
    ratio = a[:,0]/a[:,1]
    print(f'{k:18s} n_spec {len(v):4d} n_id {nid:4d} | 105/134 median {np.median(ratio):.2f} [q10 {np.quantile(ratio,.1):.2f} q90 {np.quantile(ratio,.9):.2f}] frac>=2: {np.mean(ratio>=2):.2f} | 117/105 med {np.median(a[:,2]/a[:,0]):.3f} | 91/105 med {np.median(a[:,3]/a[:,0]):.3f} | 122/105 med {np.median(a[:,4]/a[:,0]):.3f}')

import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
inv_lib = {v:k for k,v in man['libs'].items()}
ids = pd.read_parquet(d/'identities.parquet')
mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); ident = np.load(d/'ident.npy'); lib = np.load(d/'lib.npy')
mz = np.load(d/'mz.npy', mmap_mode='r'); w = np.load(d/'w.npy', mmap_mode='r')
mh = man['adducts']['[M+H]+']
smarts = sys.argv[1]; maxmass = float(sys.argv[2]); losses = [float(x) for x in sys.argv[3:]]
p = Chem.MolFromSmarts(smarts)
small = ids[ids.mono_mass < maxmass]
tg = [i for i, s in zip(small.index, small.smiles) if (m := Chem.MolFromSmiles(s)) is not None and m.HasSubstructMatch(p)]
rows_all = np.flatnonzero(np.isin(ident, np.array(tg)) & (mode == 1) & (add == mh))
print(len(tg), 'identities', len(rows_all), 'spectra')
for i in tg:
    rows = rows_all[ident[rows_all] == i]
    if not len(rows): continue
    P = ids.iloc[i].mono_mass + 1.007276
    r = rows[np.argmax([np.asarray(w[x], float).max() for x in rows])] if len(rows) else None
    for r in rows[:2]:
        m = np.asarray(mz[r]); ww = np.asarray(w[r], float)**2
        ls = []
        for L in losses:
            j = np.abs((P - m) - L) <= 0.006
            ls.append(f'-{L:.3f}:{ww[j].max() if j.any() else 0:.2f}')
        o = np.argsort(-ww)
        pk = ' '.join(f'{m[k]:.3f}:{ww[k]:.2f}' for k in o[:7] if m[k] > 0)
        print(f'{ids.iloc[i].smiles[:55]:55s} {" ".join(ls)} | {pk}')

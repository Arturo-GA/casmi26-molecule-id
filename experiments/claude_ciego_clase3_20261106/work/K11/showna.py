import sys, json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
ids = pd.read_parquet(d / 'identities.parquet')
man = json.loads((d / 'manifest.json').read_text())
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(d / 'ident.npy', mmap_mode='r'))
prec = np.load(d / 'prec.npy', mmap_mode='r')
mz = np.load(d / 'mz.npy', mmap_mode='r')
w = np.load(d / 'w.npy', mmap_mode='r')
add = np.asarray(np.load(d / 'adduct.npy', mmap_mode='r'))
lib = np.load(d / 'lib.npy', mmap_mode='r')
q = Chem.MolFromSmarts(sys.argv[1])
want = sys.argv[2]
lo, hi = float(sys.argv[3]), float(sys.argv[4])
maxn = int(sys.argv[5]) if len(sys.argv) > 5 else 25
code = man['adducts'][want]
rows_all = np.flatnonzero(add == code)
ids_sel = set(ident[rows_all].tolist())
mono = ids.mono_mass.to_numpy()
n = 0
for i in sorted(ids_sel):
    if not (lo <= mono[i] <= hi):
        continue
    m = Chem.MolFromSmiles(ids.iloc[i].smiles)
    if m is None or not m.HasSubstructMatch(q):
        continue
    rows = [r for r in np.flatnonzero(ident == i) if add[r] == code]
    print('#', ids.iloc[i].formula, ids.iloc[i].smiles)
    for r in rows[:3]:
        pk = [(float(a), float(b)) for a, b in zip(mz[r], w[r]) if a > 0]
        pk.sort(key=lambda x: -x[1])
        print('   ', inv_lib.get(int(lib[r])), 'prec', round(float(prec[r]), 4),
              ' '.join(f'{a:.4f}:{b:.2f}' for a, b in pk[:12]))
    n += 1
    if n >= maxn:
        break

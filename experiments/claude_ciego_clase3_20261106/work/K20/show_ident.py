import sys, json, numpy as np, pandas as pd
X = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ident = np.load(X + 'ident.npy', mmap_mode='r')
prec = np.load(X + 'prec.npy', mmap_mode='r')
add = np.load(X + 'adduct.npy', mmap_mode='r')
lib = np.load(X + 'lib.npy', mmap_mode='r')
mz = np.load(X + 'mz.npy', mmap_mode='r'); w = np.load(X + 'w.npy', mmap_mode='r')
man = json.loads(open(X + 'manifest.json').read())
inv_add = {v: k for k, v in man['adducts'].items()}; inv_lib = {v: k for k, v in man['libs'].items()}
ids = [int(a) for a in sys.argv[1:]]
rows = np.flatnonzero(np.isin(np.asarray(ident), ids))
print(len(rows), 'spectra')
for r in rows[:40]:
    o = np.argsort(-w[r])
    pk = [(round(float(mz[r][j]), 4), round(float(w[r][j])**2, 3)) for j in o if mz[r][j] > 0]
    print(int(ident[r]), inv_lib.get(int(lib[r])), inv_add.get(int(add[r])), round(float(prec[r]), 4), pk[:16])

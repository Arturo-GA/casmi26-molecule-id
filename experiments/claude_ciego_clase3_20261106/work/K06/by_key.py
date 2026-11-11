import sys, json, numpy as np, pandas as pd
from pathlib import Path
IDX = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
ids = pd.read_parquet(IDX/'identities.parquet')
man = json.loads((IDX/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
ident = np.asarray(np.load(IDX/'ident.npy', mmap_mode='r'))
prec = np.load(IDX/'prec.npy', mmap_mode='r'); mode = np.load(IDX/'mode.npy', mmap_mode='r')
add = np.load(IDX/'adduct.npy', mmap_mode='r'); lib = np.load(IDX/'lib.npy', mmap_mode='r')
mz = np.load(IDX/'mz.npy', mmap_mode='r'); w = np.load(IDX/'w.npy', mmap_mode='r')
for key in sys.argv[1:]:
    sel = ids.index[ids.inchikey14 == key]
    if not len(sel): print('NOT IN TRAIN', key); continue
    i = int(sel[0]); r = ids.iloc[i]; rows = np.flatnonzero(ident == i)
    print(f'--- {key} {r.smiles} {r.formula} nspec={len(rows)}')
    for row in rows:
        md = 'pos' if mode[row]==1 else 'neg'
        pk = sorted([(float(a), float(b)**2) for a,b in zip(mz[row], w[row]) if a>0], key=lambda t:-t[1])
        if not pk: print(f'   {md} {inv_lib.get(int(lib[row]))} {inv_add.get(int(add[row]))} prec {prec[row]:.4f} | (no peaks>=1%)'); continue
        mx = pk[0][1]
        print(f'   {md} {inv_lib.get(int(lib[row]))} {inv_add.get(int(add[row]))} prec {prec[row]:.4f} | ' + ' '.join(f'{a:.4f}:{b/mx:.3f}' for a,b in pk[:16]))

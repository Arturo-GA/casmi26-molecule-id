"""Muestra los espectros del indice de analogos (tools/analog_index) para identidades cuyo SMILES contiene un patron SMARTS."""
import os, sys, json
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
patt = Chem.MolFromSmarts(sys.argv[1])
mlo, mhi = float(os.environ.get('MLO','0')), float(os.environ.get('MHI','5000'))
ids = pd.read_parquet(D/'identities.parquet')
sub = ids[(ids.mono_mass >= mlo) & (ids.mono_mass <= mhi)]
keep = []
for i, s in zip(sub.index, sub.smiles):
    m = Chem.MolFromSmiles(s)
    if m is not None and m.HasSubstructMatch(patt):
        keep.append(i)
print(len(keep), 'identidades con el patron en el rango de masa')
ident = np.asarray(np.load(D/'ident.npy', mmap_mode='r'))
mode = np.load(D/'mode.npy', mmap_mode='r'); prec = np.load(D/'prec.npy', mmap_mode='r'); add = np.load(D/'adduct.npy', mmap_mode='r'); lib = np.load(D/'lib.npy', mmap_mode='r')
mz = np.load(D/'mz.npy', mmap_mode='r'); w = np.load(D/'w.npy', mmap_mode='r')
man = json.loads((D/'manifest.json').read_text()); inv_add = {v:k for k,v in man['adducts'].items()}; inv_lib = {v:k for k,v in man['libs'].items()}
pos = ids.index.get_indexer(keep)
rowsel = np.flatnonzero(np.isin(ident, pos))
maxs = int(os.environ.get('MAXS','3'))
cnt = {}
for r in rowsel:
    k = int(ident[r]); cnt[k] = cnt.get(k, 0) + 1
    if cnt[k] > maxs or int(mode[r]) != 1: continue
    m = np.asarray(mz[r], float); ww = np.asarray(w[r], float)
    o = np.argsort(-ww); pk = ' '.join(f'{m[j]:.3f}:{ww[j]**2/ (ww[o[0]]**2):.2f}' for j in o[:12] if m[j] > 0)
    print(f"{ids.iloc[k].formula:<14} prec {float(prec[r]):.3f} {inv_add.get(int(add[r]),'?'):<11} {inv_lib.get(int(lib[r]),'?'):<8} {ids.iloc[k].smiles}\n      {pk}")

# Inspect train analog index (tools/analog_index) for serotonin/tryptamine conjugates: top>=1% peaks per spectrum.
import os, sys, json
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
IDX = Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
ids = pd.read_parquet(IDX/'identities.parquet')
man = json.loads((IDX/'manifest.json').read_text())
inv_add = {v:k for k,v in man['adducts'].items()}
inv_lib = {v:k for k,v in man['libs'].items()}
patts = {k: Chem.MolFromSmarts(v) for k,v in json.loads(sys.argv[1]).items()}
maxshow = int(sys.argv[2]) if len(sys.argv)>2 else 30
hits = {}
for i, smi in enumerate(ids.smiles):
    if not isinstance(smi,str): continue
    # quick prefilter
    if 'c' not in smi: continue
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    for k,p in patts.items():
        if m.HasSubstructMatch(p):
            hits.setdefault(k, []).append(i)
ident = np.load(IDX/'ident.npy', mmap_mode='r')
prec = np.load(IDX/'prec.npy', mmap_mode='r')
mode = np.load(IDX/'mode.npy', mmap_mode='r')
add = np.load(IDX/'adduct.npy', mmap_mode='r')
lib = np.load(IDX/'lib.npy', mmap_mode='r')
mz = np.load(IDX/'mz.npy', mmap_mode='r')
w = np.load(IDX/'w.npy', mmap_mode='r')
allid = np.asarray(ident)
for k, lst in hits.items():
    print('=====', k, len(lst), 'identities')
    for i in lst[:maxshow]:
        rows = np.flatnonzero(allid == i)
        r = ids.iloc[i]
        print(f'--- {r.smiles}  {r.formula}  M={r.mono_mass:.4f}  nspec={len(rows)}')
        for row in rows[:6]:
            if mode[row] != 1: 
                print(f'   [neg] {inv_add.get(int(add[row]))} prec {prec[row]:.4f}'); continue
            pk = [(float(a), float(b)**2) for a,b in zip(mz[row], w[row]) if a>0]
            if not pk: continue
            mx = max(b for a,b in pk)
            pk = sorted(pk, key=lambda t:-t[1])
            s = ' '.join(f'{a:.4f}:{b/mx:.3f}' for a,b in pk[:14])
            print(f'   {inv_lib.get(int(lib[row]))} {inv_add.get(int(add[row]))} prec {prec[row]:.4f} | {s}')

"""Find train identities (analog index, tools/) with N-alkyl-N-(furylmethyl)carbamoyl / dimethylaminopropyl-urea motifs
and print their top-16 peaks, to compare furan-2-yl vs furan-3-yl fragmentation. Read-only, CPU 1 thread."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
IDX = Path(__file__).resolve().parents[2] / 'tools' / 'analog_index'
ids = pd.read_parquet(IDX / 'identities.parquet')
man = json.loads((IDX / 'manifest.json').read_text())
inv_add = {v: k for k, v in man['adducts'].items()}; inv_lib = {v: k for k, v in man['libs'].items()}
pats = {k: Chem.MolFromSmarts(v) for k, v in dict(
    et_fur2_CO='[CH3][CH2]N([CH2]c1ccco1)C(=O)',
    et_fur3_CO='[CH3][CH2]N([CH2]c1ccoc1)C(=O)',
    et_fur2_urea='[CH3][CH2]N([CH2]c1ccco1)C(=O)N',
    et_fur3_urea='[CH3][CH2]N([CH2]c1ccoc1)C(=O)N',
    dmap_urea='O=C(N)N[CH2][CH2][CH2]N([CH3])[CH3]',
    dmap_amideN='C(=O)N[CH2][CH2][CH2]N([CH3])[CH3]',
    edu='[CH3][CH2]NC(=O)N[CH2][CH2][CH2]N([CH3])[CH3]',
).items()}
want = sys.argv[1].split(',') if len(sys.argv) > 1 else list(pats)
sub = ids[ids.smiles.str.contains('N', na=False)]
hits = {k: [] for k in want}
for i, s in zip(sub.index, sub.smiles):
    if 'o' not in s and 'CCCN' not in s:
        continue
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    for k in want:
        if m.HasSubstructMatch(pats[k]):
            hits[k].append(i)
for k in want:
    print(f'== {k}: {len(hits[k])} identities')
show = int(os.environ.get('SHOW', '0'))
if show:
    ident = np.load(IDX / 'ident.npy', mmap_mode='r'); prec = np.load(IDX / 'prec.npy', mmap_mode='r')
    add = np.load(IDX / 'adduct.npy', mmap_mode='r'); lib = np.load(IDX / 'lib.npy', mmap_mode='r')
    mz = np.load(IDX / 'mz.npy', mmap_mode='r'); w = np.load(IDX / 'w.npy', mmap_mode='r')
    ident_arr = np.asarray(ident)
    for k in want:
        for i in hits[k][:show]:
            rows = np.flatnonzero(ident_arr == i)
            print(f'--- [{k}] {ids.smiles[i]}  {ids.formula[i]}  nspec={len(rows)}')
            for r in rows[:4]:
                pk = sorted([(float(a), float(b) ** 2) for a, b in zip(mz[r], w[r]) if a > 0], key=lambda x: -x[1])
                mx = pk[0][1] if pk else 1
                print(f'    {inv_lib.get(int(lib[r]))} {inv_add.get(int(add[r]))} prec {float(prec[r]):.4f}: ' +
                      ' '.join(f'{a:.3f}:{b / mx:.2f}' for a, b in pk[:12]))

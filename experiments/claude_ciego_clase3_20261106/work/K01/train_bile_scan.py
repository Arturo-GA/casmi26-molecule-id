"""Scan train identities (analog index) for steroid/bile-acid conjugates relevant to K01.
Prints top-16 peaks of their spectra to compare fragment patterns (e.g. acetyl migration to amino acid).
Reads only tools/analog_index (allowed)."""
import os, sys, json, re
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

IDX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index'
ids = pd.read_parquet(f'{IDX}/identities.parquet')
man = json.loads(open(f'{IDX}/manifest.json').read())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.load(f'{IDX}/ident.npy', mmap_mode='r')
prec = np.load(f'{IDX}/prec.npy', mmap_mode='r')
add = np.load(f'{IDX}/adduct.npy', mmap_mode='r')
lib = np.load(f'{IDX}/lib.npy', mmap_mode='r')
mz = np.load(f'{IDX}/mz.npy', mmap_mode='r')
w = np.load(f'{IDX}/w.npy', mmap_mode='r')

mode = sys.argv[1] if len(sys.argv) > 1 else 'acetyl_amide'
steroid = Chem.MolFromSmarts('C1CC2CCC3C(CCC4CCCC34)C2CC1')
acetylO = Chem.MolFromSmarts('[CH3]C(=O)O[CX4]')
glu_amide = Chem.MolFromSmarts('C(=O)N[CH](CCC(=O)[OX2H1,OX1-,OX2])C(=O)[OX2]')
amide_any = Chem.MolFromSmarts('[CX3](=O)[NX3][CX4]C(=O)[OX2]')

f = ids.formula.str
cand = ids[f.contains('N') & ids.formula.str.match(r'^C(2[4-9]|3\d|4\d)H')]
print('prefilter', len(cand))
sel = []
for r in cand.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(steroid):
        continue
    if mode == 'acetyl_amide':
        if m.HasSubstructMatch(acetylO) and m.HasSubstructMatch(amide_any):
            sel.append(r.Index)
    elif mode == 'glu':
        if m.HasSubstructMatch(glu_amide):
            sel.append(r.Index)
    elif mode == 'acetyl_any':
        if m.HasSubstructMatch(acetylO):
            sel.append(r.Index)
print('selected identities', len(sel))
identarr = np.asarray(ident)
for i in sel:
    r = ids.loc[i]
    rows = np.flatnonzero(identarr == i)
    print(f'\n== {r.formula} {r.mono_mass:.4f} {r.smiles}  ({len(rows)} spectra)')
    shown = 0
    for row in rows:
        a = inv_add.get(int(add[row]), '?')
        if a not in ('[M+H]+', '[M+Na]+', '[M+NH4]+'):
            continue
        pk = sorted(zip(mz[row], w[row]), key=lambda t: -t[0])
        pk = [(float(x), float(y)) for x, y in pk if x > 0]
        print(f'  {a} prec {float(prec[row]):.4f} lib {inv_lib.get(int(lib[row]))}: ' +
              ' '.join(f'{x:.3f}:{y * y:.2f}' for x, y in pk))
        shown += 1
        if shown >= 4:
            break

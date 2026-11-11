import os, sys, json
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
IDX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index'
ids = pd.read_parquet(f'{IDX}/identities.parquet')
man = json.loads(open(f'{IDX}/manifest.json').read())
inv_add = {v: k for k, v in man['adducts'].items()}
ident = np.asarray(np.load(f'{IDX}/ident.npy', mmap_mode='r'))
add = np.asarray(np.load(f'{IDX}/adduct.npy', mmap_mode='r'))
prec = np.load(f'{IDX}/prec.npy', mmap_mode='r')
mz = np.load(f'{IDX}/mz.npy', mmap_mode='r'); w = np.load(f'{IDX}/w.npy', mmap_mode='r')
tmpl = Chem.MolFromSmarts('[CH3]C([CH2][CH2]C(=O)[OX2H1])C1CCC2C3CCC4CCCCC4(C)C3CCC12C')
ester_ring = Chem.MolFromSmarts('[C;R][OX2]C(=O)[#6]')
cand = ids[ids.formula.str.contains('N') & ids.formula.str.match(r'^C(2[6-9]|3\d|4\d)H')]
n = 0
for r in cand.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(tmpl) or not m.HasSubstructMatch(ester_ring): continue
    rows = np.flatnonzero(ident == r.Index)
    print(f'\n== {r.formula} {r.mono_mass:.4f} {r.smiles} ({len(rows)} spectra)')
    k = 0
    for row in rows:
        a = inv_add.get(int(add[row]), '?')
        if a not in ('[M+H]+', '[M+Na]+'): continue
        pk = sorted([(float(x), float(y)) for x, y in zip(mz[row], w[row]) if x > 0], key=lambda t: -t[0])
        print(f'  {a} prec {float(prec[row]):.4f}: ' + ' '.join(f'{x:.3f}:{y*y:.2f}' for x, y in pk))
        k += 1
        if k >= 2: break
    n += 1
print('n', n)

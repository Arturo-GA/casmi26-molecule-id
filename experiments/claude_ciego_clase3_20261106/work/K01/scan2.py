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
prec = np.load(f'{IDX}/prec.npy', mmap_mode='r'); add = np.load(f'{IDX}/adduct.npy', mmap_mode='r')
mz = np.load(f'{IDX}/mz.npy', mmap_mode='r'); w = np.load(f'{IDX}/w.npy', mmap_mode='r')
steroid = Chem.MolFromSmarts('C1CC2CCC3C(CCC4CCCC34)C2CC1')
pats = {
 'glu_amide24': Chem.MolFromSmarts('[CH2][CH2]C(=O)N[CH](CCC(=O)[OH])C(=O)[OH]'),
 'glu_3N': Chem.MolFromSmarts('[CH1;R]([CH2;R])([CH2;R])N[CH](CCC(=O)[OH])C(=O)[OH]'),
 'glu_any': Chem.MolFromSmarts('N[CH](CCC(=O)O)C(=O)O'),
}
want = sys.argv[1]
maxshow = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cand = ids[ids.formula.str.contains('N') & ids.formula.str.match(r'^C(2[6-9]|3\d|4\d)H')]
n = 0
for r in cand.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    if m is None or not m.HasSubstructMatch(steroid) or not m.HasSubstructMatch(pats[want]):
        continue
    rows = np.flatnonzero(ident == r.Index)
    print(f'\n== {r.formula} {r.mono_mass:.4f} {r.smiles} ({len(rows)} spectra)')
    k = 0
    for row in rows:
        a = inv_add.get(int(add[row]), '?')
        if a not in ('[M+H]+', '[M+Na]+'):
            continue
        pk = sorted([(float(x), float(y)) for x, y in zip(mz[row], w[row]) if x > 0], key=lambda t: -t[0])
        print(f'  {a} prec {float(prec[row]):.4f}: ' + ' '.join(f'{x:.3f}:{y*y:.2f}' for x, y in pk))
        k += 1
        if k >= maxshow: break
    n += 1
print('n identities', n)

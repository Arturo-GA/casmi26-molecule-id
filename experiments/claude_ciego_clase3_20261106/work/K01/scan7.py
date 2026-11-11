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
targets = {'NAcGlu': 'CC(=O)NC(CCC(=O)O)C(=O)O', 'NAcSer': 'CC(=O)NC(CO)C(=O)O', 'OAcSer': 'CC(=O)OCC(N)C(=O)O',
           'NOAc2Ser': 'CC(=O)NC(COC(C)=O)C(=O)O', 'NacetoacetylGlu': 'CC(=O)CC(=O)NC(CCC(=O)O)C(=O)O',
           'NAcGluOMe5': 'COC(=O)CCC(NC(C)=O)C(=O)O', 'NAcGluOMe1': 'COC(=O)C(CCC(=O)O)NC(C)=O', 'NAcAsp': 'CC(=O)NC(CC(=O)O)C(=O)O',
           'NAcThr': 'CC(=O)NC(C(C)O)C(=O)O', 'GluOMe5': 'COC(=O)CCC(N)C(=O)O', 'NformylGlu': 'O=CNC(CCC(=O)O)C(=O)O'}
from rdkit.Chem import inchi
def k14(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14]
keymap = {k14(s): n for n, s in targets.items()}
sub = ids[ids.inchikey14.isin(keymap)]
for r in sub.itertuples():
    rows = np.flatnonzero(ident == r.Index)
    print(f'\n== {keymap[r.inchikey14]} {r.formula} {r.smiles} ({len(rows)} spectra)')
    k = 0
    for row in rows:
        a = inv_add.get(int(add[row]), '?')
        if a not in ('[M+H]+', '[M+Na]+'): continue
        pk = sorted([(float(x), float(y)) for x, y in zip(mz[row], w[row]) if x > 0], key=lambda t: -t[0])
        print(f'  {a} prec {float(prec[row]):.4f}: ' + ' '.join(f'{x:.3f}:{y*y:.2f}' for x, y in pk))
        k += 1
        if k >= 4: break
missing = [n for n, s in targets.items() if k14(s) not in set(sub.inchikey14)]
print('not in train:', missing)

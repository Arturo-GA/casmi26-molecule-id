import json, numpy as np, pandas as pd, collections
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
ident = np.load(D / 'ident.npy'); mz = np.load(D / 'mz.npy', mmap_mode='r'); prec = np.load(D/'prec.npy')
steroid = set(pd.read_csv('train_steroids.csv').i.tolist())
isst = np.isin(ident, list(steroid))
rows = np.flatnonzero(isst)
M = np.asarray(mz[rows])
def has(t, tol=0.004):
    return (np.abs(M - t) <= tol).any(axis=1)
pats = {'7OH': 'C1CCC2C(C1)CC(O)C1C2CCC2CCCC12', '12OH': 'C1CCC2C(C1)CCC1C2CC(O)C2CCCC12', '6OH': 'C1CCC2C(C1)C(O)CC1C2CCC2CCCC12'}
P = {k: Chem.MolFromSmarts(v) for k, v in pats.items()}
cache = {}
def oh(i):
    if i not in cache:
        m = Chem.MolFromSmiles(ids.loc[i, 'smiles'])
        cache[i] = ''.join(k for k, p in P.items() if m.HasSubstructMatch(p)) or 'none'
    return cache[i]
for label, targets in [('v1 O-frags 229.1587+297.2207', [229.1587, 297.2207]), ('229.1587', [229.1587]), ('297.2207', [297.2207]), ('v2 211.1488', [211.1488]), ('229.1952', [229.1952]), ('230.1023', [230.1023]), ('244.1179', [244.1179]), ('500.3375', [500.3375]), ('486.3218', [486.3218])]:
    sel = np.ones(len(rows), bool)
    for t in targets: sel &= has(t)
    r = rows[sel]
    c = collections.Counter(oh(int(ident[x])) for x in r)
    print(label, 'spectra', sel.sum(), 'identities', len(set(ident[r])), dict(c))
    if label.startswith('500') or label.startswith('244') or label.startswith('v1'):
        for x in list(dict.fromkeys(ident[r]))[:12]:
            print('   ', ids.loc[int(x), 'formula'], ids.loc[int(x), 'smiles'])

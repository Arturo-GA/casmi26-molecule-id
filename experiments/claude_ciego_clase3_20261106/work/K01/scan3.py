import os, sys, json, collections
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
IDX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index'
ids = pd.read_parquet(f'{IDX}/identities.parquet')
man = json.loads(open(f'{IDX}/manifest.json').read())
inv_add = {v: k for k, v in man['adducts'].items()}
inv_lib = {v: k for k, v in man['libs'].items()}
ident = np.asarray(np.load(f'{IDX}/ident.npy', mmap_mode='r'))
add = np.asarray(np.load(f'{IDX}/adduct.npy', mmap_mode='r'))
lib = np.asarray(np.load(f'{IDX}/lib.npy', mmap_mode='r'))
mz = np.load(f'{IDX}/mz.npy', mmap_mode='r')
# 1) which spectra carry the 92.550 artifact (top16 peaks)
hit = np.zeros(len(ident), bool)
for st in range(0, len(ident), 200000):
    block = np.asarray(mz[st:st+200000])
    hit[st:st+200000] = (np.abs(block - 92.5503) <= 0.004).any(axis=1)
print('spectra with 92.550 peak:', hit.sum(), 'identities:', len(set(ident[hit])))
print('libs:', collections.Counter(inv_lib.get(int(l)) for l in lib[hit]).most_common(8))
print('adducts:', collections.Counter(inv_add.get(int(a)) for a in add[hit]).most_common(8))
steroid = Chem.MolFromSmarts('C1CC2CCC3C(CCC4CCCC34)C2CC1')
three_n = Chem.MolFromSmarts('[CH1;R]([CH2;R])([CH2;R])[NX3;!R]')
amide24 = Chem.MolFromSmarts('[CH2;!R][CH2;!R]C(=O)[NX3]')
cnt = collections.Counter(); ex = collections.defaultdict(list)
for i in sorted(set(ident[hit])):
    s = ids.loc[i, 'smiles']; m = Chem.MolFromSmiles(s)
    cls = 'other'
    if m is not None and m.HasSubstructMatch(steroid):
        cls = 'steroid'
        if m.HasSubstructMatch(three_n): cls += '+3N'
        if m.HasSubstructMatch(amide24): cls += '+24amide'
    cnt[cls] += 1
    if len(ex[cls]) < 6: ex[cls].append(ids.loc[i, 'formula'] + ' ' + s)
print(cnt)
for k, v in ex.items():
    print('--', k)
    for x in v: print('   ', x)

"""For train spectra whose top fragment is 84.081 (C5H10N+), compare 56/84, 55/84, 67/84, 82/84 by piperidine class."""
import sys, json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
IX = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids = pd.read_parquet(IX + 'identities.parquet')
mzs = np.load(IX + 'mz.npy', mmap_mode='r'); ws = np.load(IX + 'w.npy', mmap_mode='r')
ident = np.load(IX + 'ident.npy'); add = np.load(IX + 'adduct.npy'); mode = np.load(IX + 'mode.npy')
classes = {
 'pip2_Csub': '[NX3;H1;!$(N-C=O);!$(N-c);!$(N-S)]1[CX4;H1]([#6;!R1,R2,R3])[CH2][CH2][CH2][CH2]1',
 'pip2_any': '[NX3;H1;!$(N-C=O);!$(N-c);!$(N-S)]1[CX4;H1]([#6])[CH2][CH2][CH2][CH2]1',
 'pip4_C': '[NX3;H1;!$(N-C=O);!$(N-c);!$(N-S)]1[CH2][CH2][CX4;H1]([#6])[CH2][CH2]1',
 'pip4_O': '[NX3;H1;!$(N-C=O);!$(N-c);!$(N-S)]1[CH2][CH2][CX4;H1]([O,N,S])[CH2][CH2]1',
 'pip3_any': '[NX3;H1;!$(N-C=O);!$(N-c);!$(N-S)]1[CH2][CX4;H1]([#6,O,N])[CH2][CH2][CH2]1',
}
pats = {k: Chem.MolFromSmarts(v) for k, v in classes.items()}
# candidate spectra: [M+H]+ positive with 84.081 being the top fragment
top_mz = np.asarray(mzs[:, 0])  # stored sorted? check order by weight
w0 = np.asarray(ws[:, 0], np.float32)
# find max weight column per row
W = np.asarray(ws, np.float32); M = np.asarray(mzs, np.float32)
am = W.argmax(axis=1)
topm = M[np.arange(len(M)), am]
rows = np.flatnonzero((np.abs(topm - 84.081) < 0.006) & (add == 0))
print('spectra with base fragment 84.081:', len(rows))
idn = np.unique(ident[rows])
cls = {}
for i in idn:
    m = Chem.MolFromSmiles(ids.smiles[i])
    if m is None: continue
    c = [k for k, p in pats.items() if m.HasSubstructMatch(p)]
    cls[i] = c[0] if c else 'other'
res = []
for r in rows:
    i = int(ident[r]); w = W[r] ** 2; mz = M[r]
    b = w[np.abs(mz - 84.081) < 0.006].sum()
    def g(x):
        return w[np.abs(mz - x) < 0.006].sum() / b
    res.append(dict(cls=cls.get(i, 'other'), i=i, r56=g(56.0495), r55=g(55.0542), r67=g(67.0542), r82=g(82.0651), r57=g(57.0699), r42=g(42.0338)))
d = pd.DataFrame(res)
pd.set_option('display.width', 200)
print(d.groupby('cls')[['r56', 'r55', 'r67', 'r82', 'r57', 'r42']].median().round(3))
print(d.groupby('cls').size())
for c in ['pip2_Csub', 'pip2_any', 'pip4_C', 'pip4_O', 'pip3_any']:
    s = d[d.cls == c].drop_duplicates('i').head(12)
    for x in s.itertuples():
        print(c, f'{x.r56:.2f} {x.r55:.2f} {x.r67:.2f} {x.r82:.2f}', ids.smiles[x.i])

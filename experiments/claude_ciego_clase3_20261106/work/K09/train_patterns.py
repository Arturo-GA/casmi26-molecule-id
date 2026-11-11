import os, sys, json
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(D + "/identities.parquet")
man = json.load(open(D + "/manifest.json"))
ident = np.load(D + "/ident.npy", mmap_mode='r')
prec = np.load(D + "/prec.npy", mmap_mode='r')
add = np.load(D + "/adduct.npy", mmap_mode='r')
lib = np.load(D + "/lib.npy", mmap_mode='r')
mz = np.load(D + "/mz.npy", mmap_mode='r')
w = np.load(D + "/w.npy", mmap_mode='r')
inv_lib = {v:k for k,v in man['libs'].items()}
print(ids.columns.tolist(), len(ids))
Q = {
 'Nalkyl_4arylthiazol2amine': '[CX4;!R][NX3;H1;!R]c1nc(-c2ccccc2)cs1',
 'aryl_thiazol2amine_any': '[NX3;!R]c1nc(-c2ccccc2)cs1',
 'phenethyl_NH_hetaryl': 'c1ccccc1[CH2][CH2][NX3;H1]c(:n)',
 'methylbenzyl_NH_hetaryl': '[CH3]c1ccc([CH2][NX3;H1]c(:n))cc1',
 'phenylethyl1_NH_hetaryl': '[CH3][CH](c1ccccc1)[NX3;H1]c(:n)',
 'phenethyl_S_hetaryl': 'c1ccccc1[CH2][CH2][SX2]c(:n)',
}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
# prefilter: contains N
sm = ids.smiles.tolist()
hits = {k: [] for k in Q}
for i, s in enumerate(sm):
    if 'N' not in s and 'n' not in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for k,p in pats.items():
        if m.HasSubstructMatch(p):
            hits[k].append(i)
for k in hits: print(k, len(hits[k]))
np.save(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K09/hits.npy", np.array([hits], dtype=object), allow_pickle=True)

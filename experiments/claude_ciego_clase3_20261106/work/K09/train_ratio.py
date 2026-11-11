import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(D + "/identities.parquet")
ident = np.asarray(np.load(D + "/ident.npy", mmap_mode='r'))
prec = np.load(D + "/prec.npy", mmap_mode='r')
add = np.asarray(np.load(D + "/adduct.npy", mmap_mode='r'))
mz = np.load(D + "/mz.npy", mmap_mode='r')
w = np.load(D + "/w.npy", mmap_mode='r')
Q = {
 'phenethyl': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3;H1]c',
 'pMeBn': '[CH3]c1[cH][cH]c([CH2][NX3;H1]c)[cH][cH]1',
 'mMeBn': '[CH3]c1[cH]c([CH2][NX3;H1]c)[cH][cH][cH]1',
 'oMeBn': '[CH3]c1c([CH2][NX3;H1]c)[cH][cH][cH][cH]1',
 '1-phenylethyl': '[cH]1[cH][cH][cH][cH]c1[CH]([CH3])[NX3;H1]c',
}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
hits = {k: [] for k in Q}
for i, s in enumerate(ids.smiles.tolist()):
    if 'N' not in s and 'n' not in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for k,p in pats.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
def g(mzs,its,t):
    mm=np.abs(mzs-t)<=0.005
    return its[mm].max() if mm.any() else 0.0
print("K09 rel to 105: C8H8 0.073, C7H8 0.038, 79 0.098, 103 0.067, 91 0.008, 77 0.006")
for k,L in hits.items():
    print('=====',k)
    for i in L:
        sp = np.flatnonzero((ident == i) & (add == 0))
        rs=[]
        for j in sp:
            p=float(prec[j]); mzs=np.asarray(mz[j],float); its=np.asarray(w[j],float)**2
            ok=mzs>0; mzs=mzs[ok]; its=its[ok]
            if len(its)==0: continue
            b=g(mzs,its,105.0699)
            if b<=0 or b<its.max()*0.999: continue   # only spectra where 105 is base
            rs.append((g(mzs,its,p-104.0626)/b, g(mzs,its,p-92.0626)/b, g(mzs,its,79.0542)/b, g(mzs,its,103.0542)/b, g(mzs,its,91.0542)/b))
        if rs:
            a=np.array(rs)
            print(f"  n={len(rs):2d} C8H8 {a[:,0].mean():.3f} C7H8 {a[:,1].mean():.3f} 79 {a[:,2].mean():.3f} 103 {a[:,3].mean():.3f} 91 {a[:,4].mean():.3f}  {ids.smiles.iloc[i][:80]}")

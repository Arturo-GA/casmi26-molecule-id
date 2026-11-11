import os, json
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
 '4Ph_thiazol2amine': '[NX3;!R]c1nc(-c2[cH][cH][cH][cH][cH]2)[cH]s1',
 '5Ph_thiazol2amine': '[NX3;!R]c1n[cH]c(-c2[cH][cH][cH][cH][cH]2)s1',
 'Ph_imidazole2thione': '[#16;X1,X2]~c1~[#7]~c~c(-c2[cH][cH][cH][cH][cH]2)~[#7]~1',
 '4Ph_thiazol_any': 'c1nc(-c2[cH][cH][cH][cH][cH]2)[cH]s1',
}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
hits = {k: [] for k in Q}
for i, s in enumerate(ids.smiles.tolist()):
    if 's' not in s and 'S' not in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for k,p in pats.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
targets = {'C8H7S+135.0263':135.0263,'C9H9N2S+177.0481':177.0481,'C8H8NS+150.0372':150.0372,'C9H8NS+162.0372':162.0372}
for k, L in hits.items():
    print('=====', k, len(L))
    cnt = {t:0 for t in targets}; nsp=0
    for i in L:
        sp = np.flatnonzero((ident == i) & (add == 0))
        if len(sp)==0: continue
        nsp+=1
        found = {t:0.0 for t in targets}
        for j in sp:
            mzs = np.asarray(mz[j], float); its = np.asarray(w[j], float)**2
            ok = mzs>0; mzs=mzs[ok]; its=its[ok]
            if len(its)==0: continue
            its=its/its.max()
            for t,v in targets.items():
                mm = np.abs(mzs-v)<=0.005
                if mm.any(): found[t]=max(found[t], its[mm].max())
        for t in targets:
            if found[t]>0: cnt[t]+=1
        if len(L) <= 60 or found['C8H7S+135.0263']>0:
            print(f"  {ids.smiles.iloc[i][:70]:<70} " + ' '.join(f"{t.split('+')[0]}:{found[t]:.2f}" for t in targets))
    print('  identities with [M+H]+ spectra:', nsp, 'with peak:', cnt)

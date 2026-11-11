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
Q = {'4Ph': '[NX3;!R]c1nc(-c2[cH][cH][cH][cH][cH]2)[cH]s1', '5Ph': '[NX3;!R]c1n[cH]c(-c2[cH][cH][cH][cH][cH]2)s1'}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
ions = {'104.0495 C7H6N':104.0495,'121.0106 C7H5S':121.0106,'134.0185 C8H6S':134.0185,'135.0263 C8H7S':135.0263,'150.0372 C8H8NS':150.0372,'177.0481 core':177.0481,'160.0215 C9H6NS':160.0215,'118.0651 C8H8N':118.0651,'91.0542 C7H7':91.0542,'109.0106 C6H5S':109.0106,'89.0386 C7H5':89.0386,'102.0464 C8H6':102.0464,'117.0573 C8H7N':117.0573}
for k,p in pats.items():
    L=[i for i,s in enumerate(ids.smiles.tolist()) if ('s' in s) and (Chem.MolFromSmiles(s) is not None) and Chem.MolFromSmiles(s).HasSubstructMatch(p)]
    acc={t:[] for t in ions}; n=0
    for i in L:
        for j in np.flatnonzero((ident==i)&(add==0)):
            mzs=np.asarray(mz[j],float); its=np.asarray(w[j],float)**2; ok=mzs>0; mzs=mzs[ok]; its=its[ok]
            if len(its)==0: continue
            its=its/its.max()
            if not (np.abs(mzs-135.0263)<0.005).any(): continue
            n+=1
            for t,v in ions.items():
                mm=np.abs(mzs-v)<=0.005
                acc[t].append(its[mm].max() if mm.any() else 0)
    print(k, 'spectra with 135:', n)
    for t in ions:
        a=np.array(acc[t]); print(f"   {t:<16} present {np.mean(a>0):.2f}  mean {a.mean():.3f}")

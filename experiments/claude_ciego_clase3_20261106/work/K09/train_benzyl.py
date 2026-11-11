import numpy as np, pandas as pd
D = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(D + "/identities.parquet")
ident = np.asarray(np.load(D + "/ident.npy", mmap_mode='r'))
prec = np.load(D + "/prec.npy", mmap_mode='r')
add = np.asarray(np.load(D + "/adduct.npy", mmap_mode='r'))
mz = np.load(D + "/mz.npy", mmap_mode='r')
w = np.load(D + "/w.npy", mmap_mode='r')
targets = ['c1ccc(CNc2nc(-c3ccc4nsnc4c3)cs2)cc1','c1ccc(CNc2nc(-c3cccc(-n4cnnn4)c3)cs2)cc1','CC(=O)NCCCc1ccc(-c2csc(NCc3ccccc3)n2)cc1',
           'Cc1ccc(CNc2nnc(N3CCOCC3)c3ccccc23)cc1','Cc1ccc(CNc2nc(Nc3ccc(C)cc3)c3cnn(C)c3n2)cc1','FC(F)(F)c1cc(NCCc2ccccc2)nc(-c2ccccn2)n1',
           'O=c1[nH]c(NCCc2ccccc2)nc2ccccc12','N#Cc1ccc2nc[nH]c(=NCCc3ccccc3)c2c1','Cc1cc(NCCc2ccccc2)cc(=O)n1CCc1ccccc1','O=c1nc(NCCc2ccccc2)[nH]nc1Cc1ccccc1']
sm = ids.smiles.tolist()
idx = {s:i for i,s in enumerate(sm)}
for t in targets:
    i = idx.get(t)
    if i is None: print('not found', t); continue
    sp = np.flatnonzero((ident == i) & (add == 0))
    print('=====', t, 'nspec', len(sp))
    for j in sp[:6]:
        p = float(prec[j])
        mzs = np.asarray(mz[j], float); its = np.asarray(w[j], float)**2
        ok = mzs>0; mzs=mzs[ok]; its=its[ok]; its=its/its.max()
        o = np.argsort(mzs)
        s = ' '.join(f"{mzs[k]:.3f}:{its[k]:.2f}(-{p-mzs[k]:.3f})" for k in o if its[k]>=0.02)
        print(f"  prec {p:.4f} | {s}")

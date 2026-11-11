import os, json
import numpy as np, pandas as pd
D = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
W = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K09"
ids = pd.read_parquet(D + "/identities.parquet")
man = json.load(open(D + "/manifest.json"))
ident = np.load(D + "/ident.npy", mmap_mode='r')
prec = np.load(D + "/prec.npy", mmap_mode='r')
add = np.load(D + "/adduct.npy", mmap_mode='r')
lib = np.load(D + "/lib.npy", mmap_mode='r')
mz = np.load(D + "/mz.npy", mmap_mode='r')
w = np.load(D + "/w.npy", mmap_mode='r')
inv_lib = {v:k for k,v in man['libs'].items()}
hits = np.load(W + "/hits.npy", allow_pickle=True)[0]
identarr = np.asarray(ident)
addarr = np.asarray(add)
H = 0
def val(mzs, its, target, tol=0.006):
    m = np.abs(mzs - target) <= tol
    return its[m].max() if m.any() else 0.0
for grp in ['Nalkyl_4arylthiazol2amine','phenethyl_NH_hetaryl','methylbenzyl_NH_hetaryl','phenylethyl1_NH_hetaryl','phenethyl_S_hetaryl']:
    print('=====', grp)
    rows=[]
    for i in hits[grp]:
        sp = np.flatnonzero((identarr == i) & (addarr == 0))
        if len(sp)==0: continue
        agg=[]
        for j in sp[:40]:
            mzs = np.asarray(mz[j], float); its = np.asarray(w[j], float)**2
            ok = mzs > 0
            mzs, its = mzs[ok], its[ok]
            if len(its)==0: continue
            its = its/its.max()
            p = float(prec[j])
            agg.append((val(mzs,its,105.0699), val(mzs,its,p-104.0626), val(mzs,its,p-92.0626), val(mzs,its,91.0548), val(mzs,its,p-106.0783), val(mzs,its,79.0542)))
        if not agg: continue
        a = np.array(agg)
        rows.append((ids.smiles.iloc[i], len(sp), a.mean(0)))
    for s,n,a in rows[:40]:
        print(f"n={n:3d} 105:{a[0]:.2f} -C8H8:{a[1]:.2f} -C7H8:{a[2]:.2f} 91:{a[3]:.2f} -C8H10:{a[4]:.2f} 79:{a[5]:.2f}  {s}")

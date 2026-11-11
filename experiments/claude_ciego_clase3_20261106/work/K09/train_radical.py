import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
W = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K09"
ids = pd.read_parquet(D + "/identities.parquet")
ident = np.asarray(np.load(D + "/ident.npy", mmap_mode='r'))
prec = np.load(D + "/prec.npy", mmap_mode='r')
add = np.asarray(np.load(D + "/adduct.npy", mmap_mode='r'))
mz = np.load(D + "/mz.npy", mmap_mode='r')
w = np.load(D + "/w.npy", mmap_mode='r')
# broader groups: any N-H linked (aromatic amine) phenethyl with unsubstituted phenyl vs 4/3/2-methylbenzyl with otherwise unsubstituted ring
Q = {
 'PhCH2CH2-NH-c(arom)': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3;H1]c',
 'MeBn-NH-c(arom)': '[CH3]c1[cH][cH]c([CH2][NX3;H1]c)[cH][cH]1',
 'mMeBn-NH-c(arom)': '[CH3]c1[cH]c([CH2][NX3;H1]c)[cH][cH][cH]1',
 'oMeBn-NH-c(arom)': '[CH3]c1c([CH2][NX3;H1]c)[cH][cH][cH][cH]1',
 'PhCH(CH3)-NH-c(arom)': '[cH]1[cH][cH][cH][cH]c1[CH]([CH3])[NX3;H1]c',
}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
hits = {k: [] for k in Q}
for i, s in enumerate(ids.smiles.tolist()):
    if 'N' not in s and 'n' not in s: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    for k,p in pats.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
losses = {'-C8H8(104.0626)':104.0626,'-C7H8(92.0626)':92.0626,'-C7H7rad(91.0548)':91.0548,'-C8H9rad(105.0699)':105.0699,'-C6H6(78.0470)':78.0470}
for k,L in hits.items():
    nsp=0; nid=0
    cnt={l:0 for l in losses}; base105=0
    idcnt={l:0 for l in losses}
    for i in L:
        sp = np.flatnonzero((ident == i) & (add == 0))
        if len(sp)==0: continue
        nid+=1
        f={l:False for l in losses}
        for j in sp:
            p=float(prec[j]); mzs=np.asarray(mz[j],float); its=np.asarray(w[j],float)**2
            ok=mzs>0; mzs=mzs[ok]; its=its[ok]
            if len(its)==0: continue
            its=its/its.max(); nsp+=1
            if abs(mzs[np.argmax(its)]-105.0699)<0.005: base105+=1
            for l,v in losses.items():
                if (np.abs(mzs-(p-v))<=0.005).any():
                    cnt[l]+=1; f[l]=True
        for l in losses:
            if f[l]: idcnt[l]+=1
    print(f"{k}: identities {nid}, spectra {nsp}, base105 {base105}")
    print('   spectra with loss:', cnt)
    print('   identities with loss:', idcnt)

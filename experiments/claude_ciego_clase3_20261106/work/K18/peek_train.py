import json, re, sys
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ident=np.load(D+'ident.npy',mmap_mode='r'); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
prec=np.load(D+'prec.npy',mmap_mode='r'); add=np.load(D+'adduct.npy',mmap_mode='r'); lib=np.load(D+'lib.npy',mmap_mode='r')
# prefilter formulas: exactly one N, 3-4 O, C<=22
def ok(f):
    m=re.fullmatch(r'C(\d+)H(\d+)NO(\d)',f)
    return m and int(m.group(1))<=22 and int(m.group(3)) in (2,3,4)
sub=ids[ids.formula.map(lambda f: bool(ok(f)))]
pats={
 'pent4yn_Ile_acid':'[CH]#C[CH2][CH2]C(=O)[NH][CH](C(=O)[OH])[CH]([CH3])[CH2][CH3]',
 'acyl_Ile_acid':'[CH2,CH3][CH2]C(=O)[NH][CH](C(=O)[OH])[CH]([CH3])[CH2][CH3]',
 'acyl_Leu_acid':'[CH2,CH3][CH2]C(=O)[NH][CH](C(=O)[OH])[CH2][CH]([CH3])[CH3]',
 'aMeVal_OEt':'[CH3][CH2]OC(=O)C([CH3])([NH]C=O)[CH]([CH3])[CH3]',
 'tLeu_OEt':'[CH3][CH2]OC(=O)[CH]([NH]C=O)C([CH3])([CH3])[CH3]',
 'Leu_OEt':'[CH3][CH2]OC(=O)[CH]([NH]C=O)[CH2][CH]([CH3])[CH3]',
 'Ile_OEt':'[CH3][CH2]OC(=O)[CH]([NH]C=O)[CH]([CH3])[CH2][CH3]',
 'Ile_OMe':'[CH3]OC(=O)[CH]([NH]C=O)[CH]([CH3])[CH2][CH3]',
 'Leu_OMe':'[CH3]OC(=O)[CH]([NH]C=O)[CH2][CH]([CH3])[CH3]',
}
P={k:Chem.MolFromSmarts(v) for k,v in pats.items()}
hits={k:[] for k in pats}
for i,row in sub.iterrows():
    m=Chem.MolFromSmiles(row.smiles)
    if m is None: continue
    for k,p in P.items():
        if m.HasSubstructMatch(p): hits[k].append(i)
want=sys.argv[1:] if len(sys.argv)>1 else list(pats)
identarr=np.asarray(ident)
for k in want:
    print('=====',k,len(hits[k]))
    for i in hits[k][:12]:
        rows=np.flatnonzero(identarr==i)
        r=ids.loc[i]
        print(f'--- {r.smiles} {r.formula} nspec={len(rows)}')
        for j in rows[:3]:
            if inv_add.get(int(add[j]))!='[M+H]+': continue
            mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2
            sel=mzs>0; mzs=mzs[sel]; ww=ww[sel]; ww=ww/ww.max()
            o=np.argsort(-mzs)
            print(f'   prec {float(prec[j]):.4f} {inv_lib.get(int(lib[j]))}: '+' '.join(f'{mzs[t]:.3f}:{ww[t]:.2f}' for t in o))

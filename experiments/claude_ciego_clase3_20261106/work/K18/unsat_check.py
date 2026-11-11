import json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read()); MH=man['adducts']['[M+H]+']
ident=np.asarray(np.load(D+'ident.npy',mmap_mode='r')); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
add=np.asarray(np.load(D+'adduct.npy',mmap_mode='r'))
order=np.argsort(ident,kind='stable'); sid=ident[order]
def rows_of(i):
    a=np.searchsorted(sid,i,'left'); b=np.searchsorted(sid,i,'right'); return order[a:b]
groups={
 'a,b-unsat acyl-Leu/Ile':'[CX3]=[CX3]C(=O)[NH][CH](C(=O)[OX2])[CH2,CH1][CH1,CH2,CH3]',
 'a,b-alkynyl acyl amide':'C#CC(=O)[NH][CX4]',
 'sat acyl-Leu/Ile (alpha CH2)':'[CH2;!$(C=*)][CH2]C(=O)[NH][CH](C(=O)[OX2])[CH2,CH1][CH1,CH2,CH3]',
}
for g,s in groups.items():
    p=Chem.MolFromSmarts(s)
    sub=ids[ids.formula.str.match(r'^C\d+H\d+NO\d$')]
    n=0; f86=[]; ex=[]
    for i,row in sub.iterrows():
        m=Chem.MolFromSmiles(row.smiles)
        if m is None or not m.HasSubstructMatch(p): continue
        for j in rows_of(i):
            if add[j]!=MH: continue
            mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2; ss=mzs>0
            if not ss.any(): continue
            mzs=mzs[ss]; ww=ww[ss]/ww[ss].max()
            d=np.abs(mzs-86.0964); v=ww[d.argmin()] if d.min()<0.005 else 0.0
            f86.append(v); n+=1
            if len(ex)<8: 
                o=np.argsort(-ww)[:5]
                ex.append((row.smiles, round(v,2), [(round(mzs[t],3),round(ww[t],2)) for t in o]))
    f86=np.array(f86)
    print(f'== {g}: spectra {n}; median I(86) {np.median(f86) if n else 0:.2f}; frac I(86)>=0.5: {(f86>=0.5).mean() if n else 0:.2f}')
    for e in ex: print('   ',e)

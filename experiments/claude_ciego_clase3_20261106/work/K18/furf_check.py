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
p=Chem.MolFromSmarts('[NX3;H1;!$(NC=O);!$(NS=O)]([CX4])[CH2]c1ccc[o]1')
cand=ids[ids.smiles.str.contains('c1ccco1') & ids.formula.str.match(r'^C\d+H\d+N1?O\d$|^C\d+H\d+NO\d?$')]
n=0; r81=[]; rows=[]
for i,row in cand.iterrows():
    m=Chem.MolFromSmiles(row.smiles)
    if m is None or not m.HasSubstructMatch(p): continue
    mh=CalcExactMolWt(m)+1.007276
    for j in rows_of(i):
        if add[j]!=MH: continue
        mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2; s=mzs>0
        if not s.any(): continue
        mzs=mzs[s]; ww=ww[s]/ww[s].max()
        d=np.abs(mzs-81.0335); v=ww[d.argmin()] if d.min()<0.005 else 0.0
        d2=np.abs(mzs-(mh-80.0262)); v2=ww[d2.argmin()] if d2.min()<0.005 else 0.0
        r81.append((v,v2)); n+=1
        if len(rows)<12: rows.append((row.smiles, round(v,2), round(v2,2)))
print('secondary N-furfuryl amines, [M+H]+ spectra:',n)
a=np.array(r81)
if n:
    print('fraction with 81.034 >=0.10:',(a[:,0]>=0.10).mean(),' median 81 int:',np.median(a[:,0]))
    print('fraction with MH-C5H4O >=0.05:',(a[:,1]>=0.05).mean())
for r in rows: print(r)

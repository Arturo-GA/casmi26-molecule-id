import json, re, sys
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ident=np.asarray(np.load(D+'ident.npy',mmap_mode='r')); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
add=np.asarray(np.load(D+'adduct.npy',mmap_mode='r')); prec=np.asarray(np.load(D+'prec.npy',mmap_mode='r')); lib=np.asarray(np.load(D+'lib.npy',mmap_mode='r'))
order=np.argsort(ident,kind='stable'); sid=ident[order]
def rows_of(i):
    a=np.searchsorted(sid,i,'left'); b=np.searchsorted(sid,i,'right'); return order[a:b]
smarts={'aMeVal_OEt':'[CH3][CH2]OC(=O)C([CH3])([NH]C=O)[CH]([CH3])[CH3]',
'tLeu_OEt':'[CH3][CH2]OC(=O)[CH]([NH]C=O)C([CH3])([CH3])[CH3]',
'tLeu_OMe':'[CH3]OC(=O)[CH]([NH]C=O)C([CH3])([CH3])[CH3]',
'Ile_OMe':'[CH3]OC(=O)[CH]([NH]C=O)[CH]([CH3])[CH2][CH3]',
'Leu_OMe':'[CH3]OC(=O)[CH]([NH]C=O)[CH2][CH]([CH3])[CH3]',
'Val_OEt':'[CH3][CH2]OC(=O)[CH]([NH]C=O)[CH]([CH3])[CH3]'}
want=sys.argv[1:]
P={k:Chem.MolFromSmarts(smarts[k]) for k in want}
cand=ids[ids.smiles.str.contains('OC')]
for i,row in cand.iterrows():
    m=Chem.MolFromSmiles(row.smiles)
    if m is None: continue
    for k,p in P.items():
        if m.HasSubstructMatch(p):
            mh=CalcExactMolWt(m)+1.007276
            print(f'### {k} {row.smiles} {row.formula} MH={mh:.4f}')
            for j in rows_of(i)[:8]:
                if inv_add.get(int(add[j]))!='[M+H]+': continue
                mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2; s=mzs>0; mzs=mzs[s]; ww=ww[s]/ww[s].max(); o=np.argsort(-mzs)
                print(f'   {inv_lib.get(int(lib[j]))}: '+' '.join(f'{mzs[t]:.3f}:{ww[t]:.2f}' for t in o))

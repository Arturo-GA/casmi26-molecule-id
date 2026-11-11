import json, sys
import numpy as np, pandas as pd
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read()); inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ident=np.asarray(np.load(D+'ident.npy',mmap_mode='r')); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
add=np.asarray(np.load(D+'adduct.npy',mmap_mode='r')); lib=np.asarray(np.load(D+'lib.npy',mmap_mode='r')); prec=np.asarray(np.load(D+'prec.npy',mmap_mode='r'))
order=np.argsort(ident,kind='stable'); sid=ident[order]
for smi in sys.argv[1:]:
    hit=ids.index[ids.smiles==smi]
    for i in hit:
        a=np.searchsorted(sid,i,'left'); b=np.searchsorted(sid,i,'right')
        print('###',smi,ids.loc[i,'formula'],'nspec',b-a)
        for j in order[a:b][:6]:
            mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2; s=mzs>0; mzs=mzs[s]; ww=ww[s]/ww[s].max(); o=np.argsort(-mzs)
            print(f'   {inv_add.get(int(add[j]))} prec {prec[j]:.4f} {inv_lib.get(int(lib[j]))}: '+' '.join(f'{mzs[t]:.3f}:{ww[t]:.2f}' for t in o))

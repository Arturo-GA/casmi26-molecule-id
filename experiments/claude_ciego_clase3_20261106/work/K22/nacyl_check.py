import numpy as np, json, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
D=Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
man=json.loads((D/'manifest.json').read_text())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ids=pd.read_parquet(D/'identities.parquet')
ident=np.load(D/'ident.npy'); add=np.load(D/'adduct.npy'); lib=np.load(D/'lib.npy'); prec=np.load(D/'prec.npy')
mz=np.load(D/'mz.npy', mmap_mode='r'); w=np.load(D/'w.npy', mmap_mode='r')
cases={'Ac-Phe':('CC(=O)NC(Cc1ccccc1)C(=O)O',162.0913,208.0968),
       'Pr-Phe':('CCC(=O)NC(Cc1ccccc1)C(=O)O',176.1070,222.1125),
       'Bu-Phe':('CCCC(=O)NC(Cc1ccccc1)C(=O)O',190.1226,236.1281)}
for name,(smi,acylimm,mh) in cases.items():
    k=MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
    i=np.flatnonzero(ids.inchikey14.to_numpy()==k)
    rows=np.flatnonzero(np.isin(ident,i)&(add==0))
    res=[]
    for row in rows:
        m=np.asarray(mz[row]); ww=np.asarray(w[row])**2; ww=ww/ww.max()
        def g(t):
            kk=np.flatnonzero(np.abs(m-t)<0.004); return float(ww[kk].max()) if len(kk) else 0.0
        res.append((inv_lib[int(lib[row])],g(120.0808),g(166.0863),g(acylimm),g(mh-18.0106),g(74.0600 if name=='Pr-Phe' else (60.0444 if name=='Ac-Phe' else 88.0757))))
    df=pd.DataFrame(res,columns=['lib','120','166','acylimm','-H2O','amideH'])
    print(name, k, len(rows))
    print(df[(df['120']==1)&(df['166']>0.15)].describe().round(3).to_string())

import numpy as np, json, pandas as pd
from pathlib import Path
D=Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
man=json.loads((D/'manifest.json').read_text())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ids=pd.read_parquet(D/'identities.parquet')
ident=np.load(D/'ident.npy'); add=np.load(D/'adduct.npy'); lib=np.load(D/'lib.npy'); prec=np.load(D/'prec.npy')
mz=np.load(D/'mz.npy', mmap_mode='r'); w=np.load(D/'w.npy', mmap_mode='r')
i=np.flatnonzero(ids.inchikey14.to_numpy()=='COLNVLDHVKWLRT')
print(ids.iloc[i].to_dict('records'))
rows=np.flatnonzero(np.isin(ident,i) & (add==0))
print('n M+H spectra', len(rows))
stats=[]
for row in rows:
    m=np.asarray(mz[row]); ww=np.asarray(w[row])**2; ww=ww/ww.max()
    def g(t):
        k=np.flatnonzero(np.abs(m-t)<0.004); return float(ww[k].max()) if len(k) else 0.0
    stats.append((inv_lib[int(lib[row])], g(166.0863), g(120.0808), g(103.0542), g(107.0491), g(121.0648), g(131.0491), g(149.0597), g(148.0757)))
df=pd.DataFrame(stats, columns=['lib','166','120','103','107','121','131','149','148'])
sub=df[(df["120"]==1.0)]
print(sub.groupby('lib').agg(['mean','count']).round(3).to_string())
print(sub.head(30).to_string())

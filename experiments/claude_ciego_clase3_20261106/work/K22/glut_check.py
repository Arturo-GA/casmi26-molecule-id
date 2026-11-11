import numpy as np, json, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D=Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
man=json.loads((D/'manifest.json').read_text())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ids=pd.read_parquet(D/'identities.parquet')
ident=np.load(D/'ident.npy'); add=np.load(D/'adduct.npy'); lib=np.load(D/'lib.npy'); prec=np.load(D/'prec.npy')
mz=np.load(D/'mz.npy', mmap_mode='r'); w=np.load(D/'w.npy', mmap_mode='r')
pats={'linear_glutaryl_any':'[CH3]OC(=O)[CH2][CH2][CH2]C(=O)[NX3]',
      'branched_2Me':'[CH3]OC(=O)[CH1]([CH3])[CH2]C(=O)[NX3]',
      'branched_3Me':'[CH3]OC(=O)[CH2][CH1]([CH3])C(=O)[NX3]',
      'succinyl_Me':'[CH3]OC(=O)[CH2][CH2]C(=O)[NX3]'}
smis=ids.smiles.tolist()
for name,s in pats.items():
    q=Chem.MolFromSmarts(s)
    hit=[i for i,sm in enumerate(smis) if 'OC(=O)' in sm or 'C(=O)OC' in sm]
    hit=[i for i in hit if (m:=Chem.MolFromSmiles(smis[i])) is not None and m.HasSubstructMatch(q)]
    rows=np.flatnonzero(np.isin(ident,hit)&(add==0))
    r59=[];r101=[];r129=[];r87=[];n=0
    for row in rows:
        m_=np.asarray(mz[row]); ww=np.asarray(w[row])**2; ww=ww/ww.max()
        def g(t):
            k=np.flatnonzero(np.abs(m_-t)<0.003); return float(ww[k].max()) if len(k) else 0.0
        a59,a101,a129,a87=g(59.0491),g(101.0597),g(129.0546),g(87.0441)
        if name.startswith('linear') or name.startswith('branched'):
            r59.append(a59);r101.append(a101);r129.append(a129);r87.append(a87)
        else:
            r59.append(a59);r101.append(g(87.0441));r129.append(g(115.039));r87.append(g(73.0284))
    libs=pd.Series([inv_lib[int(lib[r])] for r in rows]).value_counts().to_dict()
    print(name,'ident',len(hit),'spectra',len(rows),libs)
    if rows.size:
        a=np.array([r59,r101,r129,r87])
        print('   frac with 59>0.05: %.2f  mean59 %.3f  mean101 %.3f mean129 %.3f mean87 %.3f'%((a[0]>0.05).mean(),a[0].mean(),a[1].mean(),a[2].mean(),a[3].mean()))
        sel=[i for i in range(len(rows)) if a[0][i]>0.05][:5]
        for i in sel:
            row=rows[i]; r=ids.iloc[int(ident[row])]
            m_=np.asarray(mz[row]); ww=np.asarray(w[row])**2; ww=ww/ww.max(); o=np.argsort(-ww)
            print('    ',r.smiles,' '.join(f'{m_[j]:.3f}:{ww[j]:.2f}' for j in o[:10] if m_[j]>0))

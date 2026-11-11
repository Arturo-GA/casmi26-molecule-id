import json, re
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read())
ident=np.asarray(np.load(D+'ident.npy',mmap_mode='r')); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
add=np.asarray(np.load(D+'adduct.npy',mmap_mode='r')); prec=np.asarray(np.load(D+'prec.npy',mmap_mode='r'))
MH=man['adducts']['[M+H]+']
def ok(f):
    m=re.fullmatch(r'C(\d+)H(\d+)NO(\d)',f)
    return m and int(m.group(1))<=24
sub=ids[ids.formula.map(lambda f: bool(ok(f)))]
# N-acyl residue (amide N-H), side chain Leu or Ile, alpha C bears C(=O)O (acid or ester)
leu=Chem.MolFromSmarts('C(=O)[NH][CH](C(=O)O)[CH2][CH]([CH3])[CH3]')
ile=Chem.MolFromSmarts('C(=O)[NH][CH](C(=O)O)[CH]([CH3])[CH2][CH3]')
grp={'Leu':[], 'Ile':[]}
for i,row in sub.iterrows():
    m=Chem.MolFromSmiles(row.smiles)
    if m is None: continue
    if m.HasSubstructMatch(leu): grp['Leu'].append(i)
    if m.HasSubstructMatch(ile): grp['Ile'].append(i)
order=np.argsort(ident,kind='stable'); sid=ident[order]
def rows_of(i):
    a=np.searchsorted(sid,i,'left'); b=np.searchsorted(sid,i,'right'); return order[a:b]
tests={'58.0651 (Ile imm-C2H4)':58.0651,'44.0495 (Leu imm-C3H6)':44.0495,'69.0699':69.0699,'86.0964':86.0964}
for g,lst in grp.items():
    n=0; cnt={k:0 for k in tests}; inten={k:[] for k in tests}; lowcut=0
    for i in lst:
        for j in rows_of(i):
            if add[j]!=MH: continue
            mzs=np.asarray(mz[j],float); ww=np.asarray(w[j],float)**2
            sel=mzs>0
            if not sel.any(): continue
            mzs=mzs[sel]; ww=ww[sel]/ww[sel].max()
            if np.abs(mzs-86.0964).min()>0.005: continue   # require immonium present
            n+=1
            if mzs.min()<50: lowcut+=1
            for k,v in tests.items():
                d=np.abs(mzs-v)
                if d.min()<=0.005:
                    cnt[k]+=1; inten[k].append(ww[d.argmin()])
    print(f'{g}: identities {len(lst)}, [M+H]+ spectra with 86: {n}, with any peak <50: {lowcut}')
    for k in tests:
        med=np.median(inten[k]) if inten[k] else 0
        print(f'   {k:26s} present {cnt[k]:4d} ({cnt[k]/max(n,1):.2f})  median rel.int {med:.3f}')

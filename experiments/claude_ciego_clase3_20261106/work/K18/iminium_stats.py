import json, re
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
ids=pd.read_parquet(D+'identities.parquet')
man=json.loads(open(D+'manifest.json').read())
ident=np.asarray(np.load(D+'ident.npy',mmap_mode='r')); mz=np.load(D+'mz.npy',mmap_mode='r'); w=np.load(D+'w.npy',mmap_mode='r')
add=np.asarray(np.load(D+'adduct.npy',mmap_mode='r')); prec=np.asarray(np.load(D+'prec.npy',mmap_mode='r'))
MH=man['adducts']['[M+H]+']; HP=1.007276
def ok(f):
    m=re.fullmatch(r'C(\d+)H(\d+)NO(\d)',f)
    return m and int(m.group(1))<=24
sub=ids[ids.formula.map(lambda f: bool(ok(f)))]
side={'Leu':'[CH2][CH]([CH3])[CH3]','Ile':'[CH]([CH3])[CH2][CH3]','tLeu':'C([CH3])([CH3])[CH3]','Nle':'[CH2][CH2][CH2][CH3]','Val':'[CH]([CH3])[CH3]'}
cterm={'acid':('[OH]',46.00548),'OMe':('O[CH3]',60.02113),'OEt':('O[CH2][CH3]',74.03678)}
pats={}
for s,ss in side.items():
    for c,(cs,loss) in cterm.items():
        pats[(s,c)]=(Chem.MolFromSmarts(f'[#6]C(=O)[NH][CH](C(=O){cs}){ss}'),loss)
grp={k:[] for k in pats}
for i,row in sub.iterrows():
    m=Chem.MolFromSmiles(row.smiles)
    if m is None: continue
    for k,(p,l) in pats.items():
        if m.HasSubstructMatch(p) and len(m.GetSubstructMatches(p))==1:
            grp[k].append((i,CalcExactMolWt(m)+HP))
order=np.argsort(ident,kind='stable'); sid=ident[order]
def rows_of(i):
    a=np.searchsorted(sid,i,'left'); b=np.searchsorted(sid,i,'right'); return order[a:b]
def has(mzs,v,tol=0.006): 
    d=np.abs(mzs-v); return d.min()<=tol
print('group  n_spec(with iminium)  P(imin-C2H4)  P(imin-C3H6)  P(imin-C4H8)  P(MH-C4H8)  P(MH-C3H6)  P(MH-C2H4)')
for k,lst in grp.items():
    loss=pats[k][1]
    n=0; c={'i28':0,'i42':0,'i56':0,'m56':0,'m42':0,'m28':0}; nm=0
    for i,mh in lst:
        imin=mh-loss
        for j in rows_of(i):
            if add[j]!=MH: continue
            mzs=np.asarray(mz[j],float); mzs=mzs[mzs>0]
            if not len(mzs): continue
            if has(mzs,imin):
                n+=1
                c['i28']+=has(mzs,imin-28.0313); c['i42']+=has(mzs,imin-42.0470); c['i56']+=has(mzs,imin-56.0626)
            nm+=1
            c['m56']+=has(mzs,mh-56.0626); c['m42']+=has(mzs,mh-42.0470); c['m28']+=has(mzs,mh-28.0313)
    if nm==0: continue
    print(f'{k[0]:5s}{k[1]:5s} ids={len(lst):3d} specs={nm:4d} with_imin={n:4d}  i-28:{c["i28"]/max(n,1):.2f} i-42:{c["i42"]/max(n,1):.2f} i-56:{c["i56"]/max(n,1):.2f} | MH-56:{c["m56"]/nm:.2f} MH-42:{c["m42"]/nm:.2f} MH-28:{c["m28"]/nm:.2f}')

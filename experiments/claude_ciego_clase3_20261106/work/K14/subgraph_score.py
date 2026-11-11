import sys, json, math
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# observed ions: (mz, intensity, mode, C,N,O, H_ion)
POS = [(236.1029,1.0,11,3,3,14),(221.0796,0.011,10,3,3,11),(190.0975,0.010,10,3,1,12),(175.0740,0.0105,9,3,1,9),
       (162.1024,0.019,9,3,0,12),(149.0708,0.041,8,2,1,9),(147.0790,0.0047,8,3,0,9),(134.0474,0.013,7,2,1,6),
       (133.0761,0.0053,8,2,0,9),(124.0506,0.0059,5,3,1,6),(124.0756,0.0051,7,1,1,10),(122.0599,0.0022,7,1,1,8),
       (121.0759,0.0097,7,2,0,9),(119.0602,0.0177,7,2,0,7),(118.0527,0.004,7,2,0,6),(110.0600,0.0066,6,1,1,8),
       (107.0604,0.0017,6,2,0,7),(106.0650,0.004,7,1,0,8),(94.0649,0.0107,6,1,0,8),(92.0494,0.0218,6,1,0,6),
       (83.0240,0.0037,3,2,1,3),(82.0653,0.0033,5,1,0,8),(81.0448,0.006,4,2,0,5),(80.0496,0.0037,5,1,0,6),
       (69.0337,0.0395,4,0,1,5),(65.0389,0.0063,5,0,0,5)]
NEG = [(216.0778,1.0,11,3,2,10),(201.0544,0.16,10,3,2,7),(200.0467,0.226,10,3,2,6),(186.0309,0.073,9,3,2,4),
       (190.0989,0.050,10,3,1,12),(160.0517,0.0167,8,3,1,6),(174.0668,0.008,9,3,1,8),(232.0727,0.016,11,3,3,10),
       (230.0940,0.016,12,3,2,12),(247.0965,0.017,12,3,3,13)]

def subgraphs(mol, maxsize):
    n = mol.GetNumAtoms()
    nbr = [set(a.GetIdx() for a in at.GetNeighbors()) for at in mol.GetAtoms()]
    seen = set()
    out = []
    # ESU-style enumeration of connected induced subgraphs up to maxsize
    def extend(sub, ext, v):
        out.append(sub)
        if len(sub) >= maxsize: return
        ext = set(ext)
        while ext:
            w = ext.pop()
            new_ext = ext | {u for u in nbr[w] if u > v and u not in sub and not any(u in nbr[s] for s in sub)}
            extend(sub | {w}, new_ext, v)
    for v in range(n):
        extend(frozenset([v]), {u for u in nbr[v] if u > v}, v)
    return out

def comp_table(mol, maxsize):
    elem = [a.GetSymbol() for a in mol.GetAtoms()]
    hs = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    tab = {}
    for sg in subgraphs(mol, maxsize):
        c = sum(1 for i in sg if elem[i]=='C'); nn = sum(1 for i in sg if elem[i]=='N'); o = sum(1 for i in sg if elem[i]=='O')
        if c+nn+o != len(sg): continue
        h = sum(hs[i] for i in sg)
        key=(c,nn,o)
        lo,hi = tab.get(key,(99,-99))
        tab[key]=(min(lo,h),max(hi,h))
    return tab

def score(smi, maxsize=14, htol=3):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    tab = comp_table(mol, maxsize)
    def chk(ions, charge):
        s=0; tot=0; miss=[]
        for (mz,it,c,nn,o,h) in ions:
            w = math.sqrt(it)
            tot += w
            key=(c,nn,o)
            ok=False
            if key in tab:
                lo,hi = tab[key]
                # ion H vs neutral subgraph H (radical/cleavage +-, proton +1)
                if lo-htol <= h <= hi+htol: ok=True
            if ok: s+=w
            else: miss.append(round(mz,2))
        return s/tot, miss
    sp, mp = chk([x for x in POS if x[2]+x[3]+x[4] <= maxsize], 1)
    sn, mn = chk([x for x in NEG if x[2]+x[3]+x[4] <= maxsize], -1)
    return sp, sn, mp, mn

if __name__ == '__main__':
    import time
    src = sys.argv[1]; outp = sys.argv[2]
    smis = [l.strip().split(',')[0] for l in open(src, encoding='utf-8') if l.strip()]
    t0=time.time(); rows=[]
    for i,s in enumerate(smis):
        r = score(s)
        if r is None: continue
        rows.append(dict(smiles=s, pos=round(r[0],3), neg=round(r[1],3), tot=round((r[0]+r[1])/2,3), miss_pos=' '.join(map(str,r[2])), miss_neg=' '.join(map(str,r[3]))))
        if time.time()-t0 > 330: print('time cap at', i); break
    df = pd.DataFrame(rows).sort_values('tot', ascending=False)
    df.to_csv(outp, index=False)
    print(len(df), 'scored in', round(time.time()-t0,1),'s')
    print(df.head(40).to_string())

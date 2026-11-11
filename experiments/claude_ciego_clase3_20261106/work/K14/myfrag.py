import json, sys, itertools, math
from collections import Counter
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
M = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956}
E = 0.00054858
pk = json.load(open('../../packets/K14.json'))
NEUT = {'C':13,'H':17,'N':3,'O':3}
def subformulas(mz, mode, tol_ppm=6):
    # ion formulas (charged) within tol, subformula of [M+H]+ or [M-H]-
    best=[]
    Hmax = NEUT['H'] + (1 if mode>0 else -1)
    for c in range(0,14):
        for n in range(0,4):
            for o in range(0,4):
                for h in range(0,Hmax+1):
                    m = c*M['C']+h*M['H']+n*M['N']+o*M['O'] - mode*E
                    if abs(m-mz)/mz*1e6 <= tol_ppm:
                        best.append(((c,h,n,o), abs(m-mz)/mz*1e6))
    best.sort(key=lambda x:x[1])
    return best
peaks=[]
for s in pk['spectra']:
    mode = 1 if s['ionization_mode']=='positive' else -1
    for mz,it in s['peaks']:
        if it < 0.004 or mz > s['precursor_mz']-1: continue
        sf = subformulas(mz, mode)
        if not sf: continue
        # prefer formula with c>=1
        f = sf[0][0]
        peaks.append(dict(mode=mode, mz=mz, it=it, f=f))
def frag_formulas(mol, maxcuts=3):
    mol = Chem.AddHs(mol)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    hcount = {a.GetIdx(): a.GetTotalNumHs() for a in Chem.RemoveHs(mol).GetAtoms()}
    m0 = Chem.RemoveHs(mol)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m0.GetBonds()]
    n = m0.GetNumAtoms()
    sym = [a.GetSymbol() for a in m0.GetAtoms()]
    hs = [a.GetTotalNumHs() for a in m0.GetAtoms()]
    adj = {i:set() for i in range(n)}
    for k,(a,b) in enumerate(bonds):
        adj[a].add((b,k)); adj[b].add((a,k))
    res = {}
    for nc in range(0, maxcuts+1):
        for cut in itertools.combinations(range(len(bonds)), nc):
            cs=set(cut)
            seen=set()
            for st in range(n):
                if st in seen: continue
                comp=[st]; seen.add(st); q=[st]
                while q:
                    x=q.pop()
                    for y,k in adj[x]:
                        if k in cs or y in seen: continue
                        seen.add(y); comp.append(y); q.append(y)
                # number of cut bonds touching this component
                touched = sum(1 for k in cs if (bonds[k][0] in comp) != (bonds[k][1] in comp))
                if touched != nc and nc>0:
                    pass
                cnt = Counter(sym[i] for i in comp)
                h = sum(hs[i] for i in comp)
                key = (cnt.get('C',0), h, cnt.get('N',0), cnt.get('O',0))
                cost = sum(1 for k in cs if (bonds[k][0] in comp) != (bonds[k][1] in comp))
                if key not in res or res[key] > cost:
                    res[key] = cost
    return res
def score(smi, verbose=False):
    mol = Chem.MolFromSmiles(smi)
    fr = frag_formulas(mol)
    tot=0; got=0; det=[]
    for p in peaks:
        w = math.sqrt(p['it']); tot += w
        c,h,nn,o = p['f']
        best=0; bk=None
        for (fc,fh,fn,fo),cost in fr.items():
            if (fc,fn,fo)!=(c,nn,o): continue
            k = h - fh
            if abs(k) > 3: continue
            k0 = 1 if p['mode']>0 else -1
            sc = 1.0/(1+0.6*cost+0.4*abs(k-k0))
            if sc>best: best=sc; bk=(cost,k)
        got += w*best
        det.append((p['mode'], round(p['mz'],4), p['it'], p['f'], round(best,2), bk))
    if verbose:
        for d in det: print(d)
    return got/tot
if __name__=='__main__':
    for line in open(sys.argv[1]):
        line=line.strip()
        if not line or line.startswith('#'): continue
        name, smi = line.split(None,1) if ' ' in line else (line, line)
        try:
            print(f'{score(smi):.4f}  {name}  {smi}')
        except Exception as ex:
            print('ERR', name, smi, ex)

import sys, itertools, json
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from collections import Counter
MASS = {'C':12.0,'H':1.0078250319,'N':14.0030740052,'O':15.9949146221,'S':31.97207069}
E = 0.00054858
peaks = json.load(open(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/packets/K08.json"))['spectra'][0]['peaks']
peaks = [(m,i) for m,i in peaks if i>=0.01]
def frag_formulas(mol, maxcuts=3):
    mol = Chem.AddHs(mol)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol()!='H']
    bonds = [b for b in mol.GetBonds() if b.GetBeginAtom().GetSymbol()!='H' and b.GetEndAtom().GetSymbol()!='H' and b.GetBondType()==Chem.BondType.SINGLE]
    bidx = [b.GetIdx() for b in bonds]
    res = set()
    for k in range(1, maxcuts+1):
        for combo in itertools.combinations(bidx, k):
            fm = Chem.FragmentOnBonds(mol, list(combo), addDummies=False)
            for frag in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
                c = Counter(a.GetSymbol() for a in frag.GetAtoms())
                res.add(tuple(sorted(c.items())))
    return res
def mz_of(c, dh):
    m = sum(MASS[e]*n for e,n in c.items()) + dh*MASS['H'] - E
    return m
def explain(smi, maxcuts=3, tol_ppm=10):
    mol = Chem.MolFromSmiles(smi)
    fr = frag_formulas(mol, maxcuts)
    out = {}
    for mz, it in peaks:
        best=None
        for f in fr:
            c = dict(f)
            for nw in range(0,4):
                cc = dict(c); cc['H']=cc.get('H',0)-2*nw; cc['O']=cc.get('O',0)-nw
                if cc['O']<0 or cc['H']<0: continue
                for dh in (-3,-2,-1,0,1,2):
                    m = mz_of(cc, dh)
                    ppm = (mz-m)/m*1e6
                    if abs(ppm)<=tol_ppm:
                        cand=(abs(ppm), nw, dh)
                        if best is None or cand<best: best=cand
        out[mz]=(it,best)
    return out
if __name__=='__main__':
    cands = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
    for s in cands:
        ex = explain(s.split()[0])
        tot = sum(it for mz,it in peaks); expl = sum(it for mz,(it,b) in ex.items() if b)
        keys = {k: ('Y' if ex[k][1] else '-') for k in ex if k in (628.35553,463.29532,129.10178,339.26816,321.25549,148.06029)}
        missing = [round(mz,2) for mz,(it,b) in ex.items() if not b and it>0.014]
        print(f"{expl/tot:.3f} {''.join(keys[k] for k in sorted(keys))} miss={missing} {s}")

import sys,pickle,statistics as st
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
miss=pickle.load(open('/tmp/r27/miss.pkl','rb'))
rec=[m for m in miss if m[1]>0]
print("fallos recuperables (verdad en el 25):",len(rec))
print("%-14s %4s %9s %8s %7s %7s"%("query","pos","mismaform","jaccard","dif","exclus"))
jacs=[];difs=[];same=0;deg=0
for mid,pos,cands,keys,truth,tsmi in rec:
    t=cands[pos-1]; top=cands[0]
    ft=frozenset(round(m,2) for m,_ in F.fragments(t))
    f0=frozenset(round(m,2) for m,_ in F.fragments(top))
    mt=Chem.MolFromSmiles(t); m0=Chem.MolFromSmiles(top)
    sf = CalcMolFormula(mt)==CalcMolFormula(m0)
    same+=sf
    u=len(ft|f0); j=len(ft&f0)/u if u else 1.0
    d=len(ft^f0); ex=len(ft-f0)
    if d<=4: deg+=1
    jacs.append(j);difs.append(d)
    print("%-14s %4d %9s %8.3f %7d %7d"%(mid[:12],pos,"si" if sf else "no",j,d,ex))
print("\nmisma formula que el top-1: %d/%d"%(same,len(rec)))
print("jaccard verdad vs top-1: mediana %.3f"%st.median(jacs))
print("diferencia simetrica: mediana %d"%st.median(difs))
print("casos casi degenerados (<=4 masas de diferencia): %d/%d"%(deg,len(rec)))

import sys,pickle,statistics as st
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
miss=pickle.load(open('/tmp/r27/miss.pkl','rb'))
rec=[m for m in miss if m[1]>0]
print("%-13s %4s %7s %6s %6s %6s %6s"%("query","pos","prec","exT","ex1","exT>60","ex1>60"))
tot=[];rows=[]
for mid,pos,cands,keys,truth,tsmi in rec:
    t=cands[pos-1]; top=cands[0]
    ft={round(m,2) for m,_ in F.fragments(t)}; f0={round(m,2) for m,_ in F.fragments(top)}
    prec=ExactMolWt(Chem.MolFromSmiles(t))+F.PROTON
    # masas ionizadas candidatas, en ventana util: 60 .. prec-5
    def win(S): return sorted(x+F.PROTON for x in S if 60 <= x+F.PROTON <= prec-5)
    eT=win(ft-f0); e1=win(f0-ft)
    rows.append((mid,pos,prec,len(ft-f0),len(f0-ft),len(eT),len(e1)))
    print("%-13s %4d %7.1f %6d %6d %6d %6d"%(mid[:12],pos,prec,len(ft-f0),len(f0-ft),len(eT),len(e1)))
print()
print("exclusivas de la verdad en ventana util: mediana %d, minimo %d, casos con 0: %d/14"%(
  st.median(r[5] for r in rows), min(r[5] for r in rows), sum(1 for r in rows if r[5]==0)))
print("exclusivas del top-1 en ventana util: mediana %d, casos con 0: %d/14"%(
  st.median(r[6] for r in rows), sum(1 for r in rows if r[6]==0)))
print("casos con al menos 1 exclusiva por cada lado: %d/14"%sum(1 for r in rows if r[5]>0 and r[6]>0))

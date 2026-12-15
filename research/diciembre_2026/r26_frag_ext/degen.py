import sys,csv,collections,time
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
P='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/base531/results/baseline_submission.csv'
rows=list(csv.DictReader(open(P)))
tot=0; t0=time.time()
qsum=[]
for r in rows:
    cands=[c for c in r['smiles'].split(';') if c]
    sig=[]; forms=[]
    for c in cands:
        fr=F.fragments(c)
        sig.append(frozenset(round(m,2) for m,_ in fr))
        m=Chem.MolFromSmiles(c)
        forms.append(CalcMolFormula(m) if m else '?')
    tot+=len(cands)
    nf=len(set(forms)); ns=len(set(sig))
    qsum.append((r['molecule_id'][:12],len(cands),nf,ns))
print("candidatos:",tot,"tiempo %.1fs -> %.1f ms/cand"%(time.time()-t0,1000*(time.time()-t0)/tot))
print("%-14s %4s %8s %10s"%("query","n","formulas","firmas"))
for q in qsum: print("%-14s %4d %8d %10d"%q)
import statistics as st
print("media firmas distintas / 25: %.2f"%st.mean(x[3] for x in qsum))
print("media formulas distintas / 25: %.2f"%st.mean(x[2] for x in qsum))
print("queries donde todos los candidatos comparten firma:",sum(1 for x in qsum if x[3]==1))

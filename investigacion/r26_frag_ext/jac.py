import sys,csv,statistics as st
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
P='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/base531/results/baseline_submission.csv'
rows=list(csv.DictReader(open(P)))
jacs=[]; difs=[]; sizes=[]; top_uniq=[]
for r in rows:
    cands=[c for c in r['smiles'].split(';') if c]
    sig=[frozenset(round(m,2) for m,_ in F.fragments(c)) for c in cands]
    sizes += [len(s) for s in sig]
    s0=sig[0]
    for s in sig[1:]:
        u=len(s0|s); i=len(s0&s)
        jacs.append(i/u if u else 1.0)
        difs.append(len(s0^s))
    # masas exclusivas del top-1 frente a la union de los otros 24
    others=set().union(*sig[1:]) if len(sig)>1 else set()
    top_uniq.append(len(s0-others))
print("firmas: mediana %d masas (p10 %d, p90 %d)"%(st.median(sizes),
      sorted(sizes)[len(sizes)//10], sorted(sizes)[9*len(sizes)//10]))
print("Jaccard top1 vs rival: mediana %.3f  media %.3f  p10 %.3f"%(
      st.median(jacs), st.mean(jacs), sorted(jacs)[len(jacs)//10]))
print("masas en diferencia simetrica: mediana %d  media %.1f"%(st.median(difs),st.mean(difs)))
print("pares con diferencia simetrica <=2 masas: %d/%d (%.1f%%)"%(
      sum(1 for d in difs if d<=2), len(difs), 100*sum(1 for d in difs if d<=2)/len(difs)))
print("masas exclusivas del top-1 frente a los otros 24: mediana %d, cero en %d/%d queries"%(
      st.median(top_uniq), sum(1 for x in top_uniq if x==0), len(top_uniq)))

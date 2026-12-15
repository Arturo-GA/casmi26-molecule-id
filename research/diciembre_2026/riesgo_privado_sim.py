import numpy as np
rng=np.random.default_rng(0)
N=275  # moleculas del privado (69% de 400)
B=20000

def p_at_least_one(r,N=N): return 1-(1-r)**N

print("A. Capa solo cola, sin perdidas estructurales")
for r,lab in [(2/294,"2 rescates/294"),(4/294,"4/294"),(6/294,"6/294"),(1/294,"1/294")]:
    print(f"  tasa {lab}: P(Delta>0)={p_at_least_one(r):.3f}  rescates esperados={r*N:.2f}  Delta medio={r*N*0.04/N:.6f}")

print("\nB. Capa de cabeza: w victorias y l derrotas esperadas por 294")
for w,l in [(2,2),(3,2),(2,3),(4,3)]:
    lam_w, lam_l = w/294*N, l/294*N
    W=rng.poisson(lam_w,B); L=rng.poisson(lam_l,B)
    # una victoria de cabeza gana ~1-1/2=0.5 .. 1-1/5=0.8; tomo 0.6 por evento
    d=(W-L)*0.6/N
    print(f"  {w}/{l} por 294: P(Delta>0)={(d>0).mean():.3f}  P(Delta<0)={(d<0).mean():.3f}  Delta medio={d.mean():+.5f}  sd={d.std():.5f}")

print("\nC. Dos finales, Kaggle toma la mejor")
for p1,p2 in [(0.85,0.40),(0.85,0.0),(0.95,0.40),(0.60,0.40)]:
    print(f"  P1={p1}, P2={p2} -> P(al menos una > bloque)={1-(1-p1)*(1-p2):.3f}")

print("\nD. Ruido del privado: sd del MRR absoluto frente a sd de la diferencia entre dos envios casi iguales")
# MRR por molecula: aproximado por la distribucion observada 0.531
# ~45% acierto en 1, 8% en 2, 5% en 3, 7% en 4-25, 35% fallo  -> comprobar media
vals=np.array([1.0,0.5,1/3]+[1/k for k in range(4,26)])
pr=np.array([0.45,0.08,0.05]+[0.07/22]*22)
pr=pr/pr.sum()*0.65
pr=np.append(pr,1-pr.sum()); vals=np.append(vals,0.0)
mu=(vals*pr).sum(); sd=np.sqrt((pr*(vals-mu)**2).sum())
print(f"  MRR medio modelado={mu:.3f}  sd por molecula={sd:.3f}  sd del MRR privado={sd/np.sqrt(N):.4f}")
for k in [1,2,5,10,50]:
    print(f"  dos envios que difieren en {k} moleculas: sd de la diferencia={sd*np.sqrt(k)/N:.5f}")

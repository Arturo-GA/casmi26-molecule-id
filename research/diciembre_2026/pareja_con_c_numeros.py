"""Ronda 79. Con la correccion: si A = arm1, las tablas cambian.
Conteos de experimentos, cabezas divergentes y su reparto (ganadas-perdidas por C):
  limpias (357): C vs arm1 27-13, con 92 divergencias en total (52 sin acertar ninguna)
                 C vs B(w_nostrat) 33-14
  np250 (250):   C vs arm1 7-7 ; C vs B 5-7
MRR limpias: arm1 0,455403 | B 0,45660 | C 0,49386
MRR np250:   arm1 0,93603? (pendiente) | B 0,94370 | C 0,94141
"""
import math, random
E_NO1 = 0.18133
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]  # reparto en las 357 limpias

def rr(rng, no1=False):
    bl=[x for x in BLOQ if not (no1 and x[0]==1)]
    tot=sum(n for _,_,n in bl); u=rng.random()*tot; acc=0
    for lo,hi,n in bl:
        acc+=n
        if u<=acc: return 0.0 if lo==0 else 1.0/rng.randint(lo,hi)
    return 0.0

print('1. Coherencia de los conteos con los MRR medidos (panel limpio, 357)')
for etq, g, p, mrr_dif in (('C vs arm1',27,13,0.49386-0.455403),
                           ('C vs B   ',33,14,0.49386-0.45660)):
    pred = (g-p)*(1-E_NO1)/357
    print(f'  {etq}: {g}-{p} cabezas netas {g-p:+d} -> prediccion {pred:+.5f}'
          f' | medido {mrr_dif:+.5f}  (resto: puestos 2-25)')

print('\n2. Lo que cambia si A = arm1')
print(f'  B frente a arm1 en limpias: {0.45660-0.455403:+.5f}  (antes crei {0.45660-0.441057:+.5f})')
print('  La ventaja de B practicamente desaparece: su caso como segunda final ya no es')
print('  calidad, es solo divergencia. Y la tabla 0/8/11 se hizo contra w_base, asi que')
print('  el hallazgo "A no acierta ni una cabeza" queda anulado hasta que se rehaga.')

print('\n3. Valor de la pareja C + A con los conteos reales (solo panel limpio)')
N = 357
def pareja(k, gA, gC, reps=4000):
    a, b = gA/k, gC/k
    s1=s2=sm=0.0
    for r in range(reps):
        rng=random.Random(3_300_000+r)
        x=y=0.0
        for _ in range(N-k):
            v=rr(rng); x+=v; y+=v
        for _ in range(k):
            u=rng.random()
            if u<a: x+=1.0; y+=rr(rng,True)
            elif u<a+b: y+=1.0; x+=rr(rng,True)
            else: x+=rr(rng,True); y+=rr(rng,True)
        X,Y=x/N,y/N
        s1+=X; s2+=Y; sm+=max(X,Y)
    return s1/reps, s2/reps, sm/reps
for etq,k,gA,gC in (('C + A(arm1)',92,13,27),('C + B',47,14,33)):
    EA,EC,EM = pareja(k,gA,gC)
    print(f'  {etq}: k={k}, a={gA/k:.3f}, b={gC/k:.3f}')
    print(f'    E[MRR] el otro {EA:.5f} | C {EC:.5f} | pareja {EM:.5f}'
          f'  -> pareja sobre C sola {EM-EC:+.5f}')
print('\n  Nota: aqui a y b son los DOS distintos de cero, al contrario que en A/B.')
print('  Eso es el cuadrante donde una pareja vale de verdad: las dos pueden ganar.')

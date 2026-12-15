"""Ronda 72, version controlada. Corrige el artefacto de la primera pasada: alli la calidad
de A cambiaba con k, porque a las moleculas divergentes les daba una tasa de acierto distinta
de la del panel. Aqui A se comporta en las divergentes EXACTAMENTE como en el panel
(a = 111/357 = 0,31092), de modo que el nivel de A es el mismo para todo k y la unica cosa que
cambia es B. Aciertos mutuamente excluyentes: si las cabezas son estructuras distintas, como
mucho una de las dos es la verdad.
"""
import random, math
NPRIV = 275
A_TOP1 = 111/357
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]

def rr_sorteo(rng, excluir_top1=False):
    bl = [b for b in BLOQ if not (excluir_top1 and b[0] == 1)]
    tot = sum(n for _,_,n in bl); u = rng.random()*tot; acc = 0
    for lo,hi,n in bl:
        acc += n
        if u <= acc:
            return 0.0 if lo == 0 else 1.0/rng.randint(lo,hi)
    return 0.0

def par(rng, k, b):
    a = A_TOP1
    sa = sb = 0.0
    for _ in range(NPRIV-k):
        v = rr_sorteo(rng); sa += v; sb += v
    for _ in range(k):
        u = rng.random()
        if u < a:   sa += 1.0; sb += rr_sorteo(rng, True)
        elif u < min(1.0, a+b): sb += 1.0; sa += rr_sorteo(rng, True)
        else: sa += rr_sorteo(rng, True); sb += rr_sorteo(rng, True)
    return sa/NPRIV, sb/NPRIV

CORTE = 730; NIVEL = 0.4317
TABB = [(4,21),(3,86),(2,52),(1,72),(0,1034),(-1,629),(-2,23),(-3,17),(-4,10),(5,192)]
def _cola():
    d, w, ws = -5, 1.0, []
    while d > -60: ws.append((d,w)); w *= 0.88; d -= 1
    tot = sum(x for _,x in ws)
    return TABB + [(dd,int(round(5167*x/tot))) for dd,x in ws if int(round(5167*x/tot))]
TAB = _cola()
def p_bronce(rng, s, sd=0.015):
    cnt = 0
    for d,n in TAB:
        p = 0.5*(1-math.erf((s-(NIVEL+d/1000.0))/(sd*1.4142135623730951)))
        cnt += sum(1 for _ in range(n) if rng.random() < p)
    return cnt + 1 <= CORTE

print(f'a = P(A acierta | cabeza divergente) = {A_TOP1:.5f}, fija (A se comporta como el panel)')
print('275 moleculas privadas, sd 0,015, 2500 repeticiones\n')
print(f"{'b':>7}{'k':>6}{'E[A]':>9}{'E[max]':>9}{'ganancia':>10}{'P(br) A':>9}{'P(br) A+B':>11}{'delta':>8}")
for b in (0.00,0.05,0.10,0.20,A_TOP1,0.40):
    for k in (5,19,40,80,150):
        em=ea=0.0; db=da=0
        for r in range(2500):
            rng = random.Random(7_000_000+r)
            A,B = par(rng,k,b); m = max(A,B)
            ea += A; em += m
            da += p_bronce(rng,A); db += p_bronce(rng,m)
        n=2500
        print(f'{b:>7.3f}{k:>6}{ea/n:>9.5f}{em/n:>9.5f}{(em-ea)/n:>+10.5f}'
              f'{da/n:>9.3f}{db/n:>11.3f}{(db-da)/n:>+8.3f}')
    print()

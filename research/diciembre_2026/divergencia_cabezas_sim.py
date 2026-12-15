"""Ronda 72. Cuantas cabezas divergentes conviene tener entre las dos finales, con 275
moleculas privadas, corrigiendo el error del modelo de la ronda 54: si las dos cabezas
son estructuras distintas, como mucho una es la verdad, asi que los aciertos de A y de B
en una molecula divergente son MUTUAMENTE EXCLUYENTES, no independientes.

Distribucion de puestos de la verdad: la medida por experimentos en las 357 limpias.
"""
import random, math

NPRIV = 275
# reparto de la verdad en las 357 limpias (ronda 71)
P_TOP1 = 111/357
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]   # (lo,hi,n); (0,0)=fuera

def rr_sorteo(rng, excluir_top1=False):
    """Un puesto al azar segun el reparto empirico; con excluir_top1, condicionado a no ser 1."""
    bl = [b for b in BLOQ if not (excluir_top1 and b[0] == 1)]
    tot = sum(n for _,_,n in bl)
    u = rng.random()*tot
    acc = 0
    for lo,hi,n in bl:
        acc += n
        if u <= acc:
            if lo == 0: return 0.0
            return 1.0/rng.randint(lo,hi)
    return 0.0

def mrr_par(rng, k, a, b):
    """Devuelve (MRR de A, MRR de B) para una realizacion del test privado."""
    sa = sb = 0.0
    for _ in range(NPRIV-k):          # listas identicas: mismo RR exacto
        v = rr_sorteo(rng); sa += v; sb += v
    for _ in range(k):                # cabezas distintas: excluyentes
        u = rng.random()
        if u < a:
            sa += 1.0; sb += rr_sorteo(rng, True)
        elif u < a+b:
            sb += 1.0; sa += rr_sorteo(rng, True)
        else:
            sa += rr_sorteo(rng, True); sb += rr_sorteo(rng, True)
    return sa/NPRIV, sb/NPRIV

# --- tablero real (ronda 70) para pasar de MRR a probabilidad de bronce
CORTE = 730; NIVEL = 0.4317
BLOQUES = [(4,21),(3,86),(2,52),(1,72),(0,1034),(-1,629),(-2,23),(-3,17),(-4,10),(5,192)]
def _cola():
    b = list(BLOQUES); resto, d, w = 5167, -5, 1.0; ws = []
    while resto > 0 and d > -60: ws.append((d,w)); w *= 0.88; d -= 1
    tot = sum(x for _,x in ws)
    return b + [(dd, int(round(5167*x/tot))) for dd,x in ws if int(round(5167*x/tot))]
TAB = _cola()

def p_bronce(rng, nuestro, sd):
    cnt = 0
    for d,n in TAB:
        mu = NIVEL + d/1000.0
        p = 0.5*(1-math.erf((nuestro-mu)/(sd*1.4142135623730951)))
        cnt += sum(1 for _ in range(n) if rng.random() < p)
    return cnt + 1 <= CORTE

def evalua(k, a, b, sd=0.015, reps=3000):
    emax = esolo = 0.0; dentro = dentro_solo = 0
    for r in range(reps):
        rng = random.Random(100000+r)
        A,B = mrr_par(rng,k,a,b)
        m = max(A,B)
        emax += m; esolo += A
        dentro += p_bronce(rng,m,sd); dentro_solo += p_bronce(rng,A,sd)
    return emax/reps, esolo/reps, dentro/reps, dentro_solo/reps

CASOS = [(0.40,0.00,'B nunca acierta la cabeza'),
         (0.35,0.05,'B acierta 1 de 8 divergentes'),
         (0.30,0.10,'B acierta 1 de 4'),
         (0.26,0.14,'razon 0,39/0,13 del decil estrecho'),
         (0.20,0.20,'A y B igual de buenos')]
KS = [0,5,10,19,30,50,75,100,150,275]

for a,b,etq in CASOS:
    print(f'\n({a:.2f}, {b:.2f})  {etq}   [sd 0,015, 3000 reps]')
    print(f"{'k':>5}{'E[max]':>10}{'E[A]':>10}{'ganancia':>11}{'P(bronce)':>12}{'solo A':>9}{'delta':>9}")
    for k in KS:
        em,ea,pb,pa = evalua(k,a,b)
        print(f'{k:>5}{em:>10.5f}{ea:>10.5f}{em-ea:>+11.5f}{pb:>12.3f}{pa:>9.3f}{pb-pa:>+9.3f}')

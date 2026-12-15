"""Ronda 75. Con la tabla real de las 19 cabezas divergentes: A acierta 0, B acierta 8,
ninguna 11 (limpias 0/4/10 de 14; np250 0/4/1 de 5).
"""
import math, random
from itertools import accumulate

print('=== 1. Es significativo que A pierda 0 de 8 decididas? ===')
n, kA = 8, 0
p_una_cola = sum(math.comb(n,i) for i in range(kA+1))/2**n
print(f'  prueba de signos sobre las {n} decididas: p una cola = {p_una_cola:.5f}'
      f' (dos colas {2*p_una_cola:.5f})')
nc, kAc = 4, 0
print(f'  solo las limpias ({nc} decididas de 14): p una cola = '
      f'{sum(math.comb(nc,i) for i in range(kAc+1))/2**nc:.5f}')
print('  n pequeno, pero el barrido es limpio: la cabeza de B no es incidental, es mejor.')

N357, N275 = 357, 275
E_NO1 = 0.18133
print('\n=== 2. Cuanto de la ventaja medida de B explican las cabezas? ===')
gan_cabezas = 4*(1-E_NO1)/N357
print(f'  4 cabezas ganadas en las 357 limpias x (1-{E_NO1}) / 357 = +{gan_cabezas:.5f}')
print(f'  ventaja total medida de B en limpio: +0,01555')
print(f'  las cabezas explican el {100*gan_cabezas/0.01555:.0f} % de la ventaja de B')
print('  o sea que su ventaja NO viene sobre todo de los puestos 2-25, como escribi')
print('  en la ronda 74: viene mas de las cabezas, y descansa en 4 moleculas.')

print('\n=== 3. Que esperar en las 275 privadas ===')
tasa_div = 19/607
k275 = tasa_div*N275
b_lim, b_tot = 4/14, 8/19
print(f'  tasa de divergencia observada: {19}/607 = {100*tasa_div:.2f} %')
print(f'  cabezas divergentes esperadas en 275: {k275:.1f}')
for b,etq in ((b_lim,'b limpio 4/14'),(b_tot,'b total 8/19')):
    print(f'  con {etq} = {b:.3f}: B gana {k275*b:.1f} cabezas, ventaja '
          f'+{k275*b*(1-E_NO1)/N275:.5f} de MRR')

print('\n=== 4. Vale la pena A como segunda final, si B domina? ===')
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]
def rr(rng, no1=False):
    bl=[x for x in BLOQ if not (no1 and x[0]==1)]
    tot=sum(n for _,_,n in bl); u=rng.random()*tot; acc=0
    for lo,hi,n in bl:
        acc+=n
        if u<=acc: return 0.0 if lo==0 else 1.0/rng.randint(lo,hi)
    return 0.0
CORTE=730; NIVEL=0.4317
TABB=[(4,21),(3,86),(2,52),(1,72),(0,1034),(-1,629),(-2,23),(-3,17),(-4,10),(5,192)]
def _cola():
    d,w,ws=-5,1.0,[]
    while d>-60: ws.append((d,w)); w*=0.88; d-=1
    t=sum(x for _,x in ws)
    return TABB+[(dd,int(round(5167*x/t))) for dd,x in ws if int(round(5167*x/t))]
TAB=_cola()
def pbr(rng,s,sd=0.015):
    c=0
    for d,n in TAB:
        p=0.5*(1-math.erf((s-(NIVEL+d/1000.0))/(sd*1.4142135623730951)))
        c+=sum(1 for _ in range(n) if rng.random()<p)
    return c+1<=CORTE
k=int(round(k275)); b=b_lim; reps=2500
acc={'A':0.0,'B':0.0,'max':0.0}; pb={'A':0,'B':0,'max':0}
for r in range(reps):
    rng=random.Random(9_000_000+r)
    sa=sb=0.0
    for _ in range(N275-k):
        v=rr(rng); sa+=v; sb+=v
    for _ in range(k):
        if rng.random()<b: sb+=1.0; sa+=rr(rng,True)      # a = 0: A nunca acierta
        else: sa+=rr(rng,True); sb+=rr(rng,True)
    A,B=sa/N275,sb/N275; M=max(A,B)
    acc['A']+=A; acc['B']+=B; acc['max']+=M
    pb['A']+=pbr(rng,A); pb['B']+=pbr(rng,B); pb['max']+=pbr(rng,M)
print(f'  k = {k} cabezas divergentes, a = 0, b = {b:.3f}, 275 privadas, sd 0,015, {reps} reps')
for kk in ('A','B','max'):
    print(f'    {kk:<4} E[MRR] {acc[kk]/reps:.5f}   P(bronce) {pb[kk]/reps:.3f}')
print(f'    la pareja sobre B solo: {(acc["max"]-acc["B"])/reps:+.5f} de MRR, '
      f'{(pb["max"]-pb["B"])/reps:+.3f} de bronce')
print(f'    la pareja sobre A solo: {(acc["max"]-acc["A"])/reps:+.5f} de MRR, '
      f'{(pb["max"]-pb["A"])/reps:+.3f} de bronce')

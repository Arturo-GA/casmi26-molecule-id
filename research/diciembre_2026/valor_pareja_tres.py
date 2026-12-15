"""Ronda 78, herramienta lista para cuando lleguen los conteos.
Valor de cada pareja posible entre tres envios, con el modelo corregido:
en una cabeza divergente los aciertos son MUTUAMENTE EXCLUYENTES.

Uso: rellenar DIV con los conteos reales y ejecutar. Mientras no lleguen, corre con
los conteos de A/B ya medidos (0 para A, 8 para B, 11 ninguna) y marcadores para C.
"""
import math, random

NPRIV, NPANEL = 275, 607      # privadas estimadas; panel donde se contaron las divergencias
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]   # reparto de la verdad, 357 limpias
E_NO1 = 0.18133

# (k, aciertos del primero, aciertos del segundo) contados en el panel de 607
DIV = {
  ('A','B'): (19, 0, 8),      # medido
  ('C','A'): (None, None, None),   # pendiente
  ('C','B'): (None, None, None),   # pendiente
}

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
        c+=sum(1 for _ in range(n) if rng.random()<0.5*(1-math.erf((s-(NIVEL+d/1000.0))/(sd*1.4142135623730951))))
    return c+1<=CORTE

def valor(k607, a_ok, b_ok, reps=2500, sd=0.015):
    """k607 cabezas divergentes contadas en 607; se escalan a las 275 privadas."""
    k = int(round(k607*NPRIV/NPANEL))
    dec = a_ok + b_ok
    a = a_ok/k607 if k607 else 0.0
    b = b_ok/k607 if k607 else 0.0
    s1=s2=sm=0.0; p1=p2=pm=0
    for r in range(reps):
        rng=random.Random(5_500_000+r)
        x=y=0.0
        for _ in range(NPRIV-k):
            v=rr(rng); x+=v; y+=v
        for _ in range(k):
            u=rng.random()
            if u<a: x+=1.0; y+=rr(rng,True)
            elif u<a+b: y+=1.0; x+=rr(rng,True)
            else: x+=rr(rng,True); y+=rr(rng,True)
        X,Y=x/NPRIV,y/NPRIV; M=max(X,Y)
        s1+=X; s2+=Y; sm+=M
        p1+=pbr(rng,X,sd); p2+=pbr(rng,Y,sd); pm+=pbr(rng,M,sd)
    n=reps
    return dict(k275=k, a=a, b=b, E1=s1/n, E2=s2/n, Emax=sm/n,
                P1=p1/n, P2=p2/n, Pmax=pm/n,
                cota_oraculo=b*(1-E_NO1)*k/NPRIV)

if __name__ == '__main__':
    for (u,v),(k,ao,bo) in DIV.items():
        if k is None:
            print(f'{u}+{v}: conteos pendientes'); continue
        r = valor(k,ao,bo)
        print(f'\n{u}+{v}: {k} divergentes en 607 -> {r["k275"]} en 275; '
              f'a={r["a"]:.3f} ({u}), b={r["b"]:.3f} ({v})')
        print(f'  E[MRR] {u} {r["E1"]:.5f} | {v} {r["E2"]:.5f} | pareja {r["Emax"]:.5f}')
        print(f'  P(bronce) {u} {r["P1"]:.3f} | {v} {r["P2"]:.3f} | pareja {r["Pmax"]:.3f}')
        print(f'  pareja sobre el mejor de los dos: '
              f'{r["Pmax"]-max(r["P1"],r["P2"]):+.3f} de bronce')
        print(f'  cota oraculo por molecula: +{r["cota_oraculo"]:.5f} de MRR')

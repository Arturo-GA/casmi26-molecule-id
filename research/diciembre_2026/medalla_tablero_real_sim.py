"""P(medalla) con la distribucion REAL del tablero (7304 equipos, 1035 empatados en 0,532).
Corte de bronce: puesto 730."""
import random, statistics
CORTE=730
# (puntaje relativo a 0,532 en milesimas, numero de equipos) - nosotros aparte
BLOQUES=[(4,21),(3,86),(2,52),(1,72),(0,1034),(-1,629),(-2,23),(-3,17),(-4,10)]
ARRIBA=192-1   # equipos con puntaje > 0,536 (mejor rango de 0,536 es 193)
NPRIV, K = 275, 19
P1, PC = 0.40, 0.45

def rr(rng,p1=P1):
    if rng.random()<p1: return 1.0
    return 1.0/rng.randint(2,25) if rng.random()<PC else 0.0

def sim(s_comp, usar_B, dB=0.0, reps=4000):
    """s_comp = sd (en puntaje) de la desviacion privado-publico de cada equipo."""
    dentro=0
    for r in range(reps):
        rng=random.Random(r)
        # nuestro privado: A y B comparten NPRIV-K cabezas
        comun=sum(rr(rng) for _ in range(NPRIV-K))
        A=(comun+sum(rr(rng) for _ in range(K)))/NPRIV
        B=(comun+sum(rr(rng,max(0,P1+dB)) for _ in range(K)))/NPRIV
        nuestro = max(A,B) if usar_B else A
        # los rivales: su privado = nuestro nivel medio + su delta publico + ruido
        nivel = 0.4317
        peores=ARRIBA*0   # los de arriba casi siempre quedan arriba, se cuentan abajo
        cnt=0
        for d,n in BLOQUES:
            # aproximacion: muestreo binomial de cuantos de los n superan nuestro privado
            # p = P(nivel + d/1000 + ruido > nuestro)
            mu = nivel + d/1000.0
            z = (nuestro-mu)/s_comp
            # normal estandar
            p = 0.5*(1-_erf(z/1.4142135623730951))
            cnt += sum(1 for _ in range(n) if rng.random()<p)
        # los 192 de arriba (>=0,536): casi todos por encima
        mu=nivel+0.005; z=(nuestro-mu)/s_comp
        p=0.5*(1-_erf(z/1.4142135623730951))
        cnt += sum(1 for _ in range(192) if rng.random()<p)
        if cnt+1 <= CORTE: dentro+=1
    return dentro/reps

import math
def _erf(x): return math.erf(x)

print('distribucion real: 1.035 equipos en 0,532; bronce en el puesto 730 de 7.304')
print(f'{"sd privado-publico":>19s} {"solo A":>8s} {"A + B (k=19)":>13s} {"ganancia":>9s}')
for s in [0.005,0.010,0.015,0.020]:
    a=sim(s,False); b=sim(s,True)
    print(f'{s:19.3f} {a:8.3f} {b:13.3f} {b-a:+9.3f}')
print()
print('escenario "mismo archivo": si nuestro A es byte a byte el notebook publico,')
print('su privado es IDENTICO al de esos 1.035 equipos y el desempate es por antiguedad del envio.')
print('Estamos en el 637 del bloque 424-1458, dentro del 730: en ese regimen la medalla se conserva.')

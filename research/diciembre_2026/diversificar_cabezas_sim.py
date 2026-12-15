"""Si cambiar una cabeza es una moneda al aire, cuanto vale que los DOS finales
difieran en k cabezas, a igualdad de calidad esperada. Kaggle se queda con el mejor."""
import random, statistics, math
NPRIV, REPS = 275, 40000
P1, PC = 0.40, 0.45      # prob. de acierto en el puesto 1; prob. de estar en 2..25 si no

def rr(rng, p1):
    if rng.random() < p1: return 1.0
    return 1.0/rng.randint(2,25) if rng.random() < PC else 0.0

def run(k, dp=0.0):
    """k cabezas distintas entre los dos envios. dp = penalizacion de calidad del segundo."""
    a=[]; b=[]; mx=[]
    for s in range(REPS):
        rng=random.Random(s)
        comun = sum(rr(rng,P1) for _ in range(NPRIV-k))
        ta = comun + sum(rr(rng,P1) for _ in range(k))
        tb = comun + sum(rr(rng,max(0.0,P1-dp)) for _ in range(k))
        a.append(ta/NPRIV); b.append(tb/NPRIV); mx.append(max(ta,tb)/NPRIV)
    return statistics.mean(a), statistics.mean(b), statistics.mean(mx)

print(f'privado {NPRIV}, {REPS} repeticiones, p1={P1}')
print('\n=== a igualdad de calidad: cuanto gana tener dos finales que difieren en k cabezas ===')
print(f'{"k":>5s} {"E[A]":>8s} {"E[max]":>8s} {"ganancia":>10s} {"sqrt(k) esperado":>17s}')
base=None
for k in [1,5,19,50,100,275]:
    ea,eb,em = run(k)
    g = em-ea
    teor = 0.6366*math.sqrt(k)*0.5/NPRIV*math.sqrt(2)/2   # orden de magnitud
    print(f'{k:5d} {ea:8.4f} {em:8.4f} {g:+10.5f} {teor:17.5f}')
print('\n=== si diversificar cuesta calidad (el segundo tiene p1 menor en dp) ===')
print(f'{"k":>5s} {"dp":>6s} {"E[A]":>8s} {"E[B]":>8s} {"E[max]":>8s} {"ganancia":>10s}')
for k in [19,50,100]:
    for dp in [0.0,0.01,0.02,0.05]:
        ea,eb,em = run(k,dp)
        print(f'{k:5d} {dp:6.2f} {ea:8.4f} {eb:8.4f} {em:8.4f} {em-ea:+10.5f}')

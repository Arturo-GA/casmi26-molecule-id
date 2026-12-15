"""Ronda 70. Cuanto vale una ganancia REAL de g en el privado, con el tablero real.
Reutiliza el modelo de medalla_tablero_real_sim.py (7304 equipos, corte de bronce 730).
Salida: P(bronce) frente a g, y la ganancia que debe dar AD-3 en el grupo ciego para valerlo.
"""
import random, math

CORTE = 730
BLOQUES = [(4,21),(3,86),(2,52),(1,72),(0,1034),(-1,629),(-2,23),(-3,17),(-4,10)]
ARRIBA = 192
NIVEL = 0.4317          # nivel medio privado estimado del bloque 0,532
NPRIV, K = 275, 19      # moleculas privadas, cabezas distintas entre A y B
P1, PC = 0.40, 0.45

def _erf(x): return math.erf(x)

def rr(rng, p1=P1):
    if rng.random() < p1: return 1.0
    return 1.0/rng.randint(2,25) if rng.random() < PC else 0.0

def sim(sd, g, usar_B=True, reps=4000):
    dentro = 0
    for r in range(reps):
        rng = random.Random(r)
        comun = sum(rr(rng) for _ in range(NPRIV-K))
        A = (comun + sum(rr(rng) for _ in range(K)))/NPRIV
        B = (comun + sum(rr(rng) for _ in range(K)))/NPRIV
        nuestro = (max(A,B) if usar_B else A) + g
        cnt = 0
        for d,n in BLOQUES + [(5,ARRIBA)]:
            mu = NIVEL + d/1000.0
            p = 0.5*(1-_erf((nuestro-mu)/(sd*1.4142135623730951)))
            cnt += sum(1 for _ in range(n) if rng.random() < p)
        if cnt + 1 <= CORTE: dentro += 1
    return dentro/reps

print('P(bronce) segun la ganancia real g, pareja A+B')
print(f"{'g':>8} " + ' '.join(f'sd={s:<7.3f}' for s in (0.005,0.010,0.015,0.020)))
base = {}
for g in (0.000,0.001,0.002,0.003,0.005,0.010):
    fila = []
    for sd in (0.005,0.010,0.015,0.020):
        p = sim(sd,g); fila.append(p)
        if g == 0.0: base[sd] = p
    print(f'{g:>8.3f} ' + ' '.join(f'{p:<10.3f}' for p in fila))

print()
print('Ganancia marginal por milesima de MRR real (media de las cuatro sd):')
for g in (0.001,0.002,0.003,0.005):
    d = [sim(sd,g)-base[sd] for sd in (0.005,0.010,0.015,0.020)]
    print(f'  g={g:.3f}  +{sum(d)/4:.4f} de probabilidad de bronce  ({min(d):+.4f} a {max(d):+.4f})')

print()
print('Puerta para AD-3 (cobertura de aductos del canal COV):')
print('  delta_total = f_ciego * delta_ciego, exacto porque MRR es una media por consulta.')
for f,etq in ((49/607,'49/607 del panel de 607'),(27/400,'27/400 solo negativas'),(0.08,'8 % redondeado')):
    print(f'  f_ciego = {f:.4f} ({etq}):')
    for g in (0.001,0.002,0.004):
        print(f'     para g={g:.3f} el grupo ciego debe subir {g/f:+.4f} de MRR'
              f'  (desde 0,29569 hasta {0.29569+g/f:.4f})')

# --- Sensibilidad: el tablero tiene 7304 equipos y arriba solo modele 2137 (hasta 0,528).
# Los 5167 restantes estan por debajo, pero con sd pequena algunos nos pasan y el corte
# de bronce esta en el 730, asi que importan. Modelo crudo: reparto geometrico de 0,527
# hacia abajo en pasos de una milesima, razon 0,88 (ajustada para sumar 5167).
def bloques_con_cola():
    b = list(BLOQUES) + [(5,ARRIBA)]
    resto, d, peso = 5167, -5, 1.0
    pesos = []
    while resto > 0 and d > -60:
        pesos.append((d, peso)); peso *= 0.88; d -= 1
    tot = sum(w for _,w in pesos)
    for dd, w in pesos:
        n = int(round(5167*w/tot))
        if n: b.append((dd, n))
    return b

def sim2(sd, g, bloques, reps=4000):
    dentro = 0
    for r in range(reps):
        rng = random.Random(r)
        comun = sum(rr(rng) for _ in range(NPRIV-K))
        A = (comun + sum(rr(rng) for _ in range(K)))/NPRIV
        B = (comun + sum(rr(rng) for _ in range(K)))/NPRIV
        nuestro = max(A,B) + g
        cnt = 0
        for d,n in bloques:
            mu = NIVEL + d/1000.0
            p = 0.5*(1-_erf((nuestro-mu)/(sd*1.4142135623730951)))
            cnt += sum(1 for _ in range(n) if rng.random() < p)
        if cnt + 1 <= CORTE: dentro += 1
    return dentro/reps

BC = bloques_con_cola()
print()
print('Con la cola de 5167 equipos por debajo de 0,528 (equipos modelados: %d)' % sum(n for _,n in BC))
print(f"{'g':>8} " + ' '.join(f'sd={s:<7.3f}' for s in (0.005,0.010,0.015,0.020)))
b0 = {}
for g in (0.000,0.001,0.002,0.003,0.005):
    fila = []
    for sd in (0.005,0.010,0.015,0.020):
        p = sim2(sd,g,BC); fila.append(p)
        if g == 0.0: b0[sd] = p
    print(f'{g:>8.3f} ' + ' '.join(f'{p:<10.3f}' for p in fila))
print('Ganancia marginal con cola:')
for g in (0.001,0.002,0.003,0.005):
    d = [sim2(sd,g,BC)-b0[sd] for sd in (0.005,0.010,0.015,0.020)]
    print(f'  g={g:.3f}  +{sum(d)/4:.4f}  ({min(d):+.4f} a {max(d):+.4f})')

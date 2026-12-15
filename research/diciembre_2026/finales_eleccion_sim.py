"""Simulacion: que dos envios finales elegir. Kaggle se queda con el MEJOR de los dos en el privado,
asi que lo que hay que maximizar es E[max(A,B)], no la media de cada uno.

Modelo: ~400 moleculas, 275 en el privado (resto publico). Para cada molecula, el rango reciproco
es una variable por envio. Dos envios que comparten el pipeline estan muy correlacionados: solo
difieren en las moleculas que tocan. Se simula con una correlacion explicita por molecula.
"""
import random, statistics

N_PRIV = 275
SEEDS = 20000

def rr_draw(rng, p1, p_tail):
    """Rango reciproco de una molecula: p1 de acertar en el puesto 1, p_tail de acertar en 2..25."""
    u = rng.random()
    if u < p1: return 1.0
    if u < p1 + p_tail:
        return 1.0 / rng.randint(2, 25)
    return 0.0

def simular(p1=0.47, p_tail=0.30, n_difieren=0, delta_p1=0.0, seed=0):
    """Dos envios identicos salvo en n_difieren moleculas, donde B tiene p1 distinta."""
    rng = random.Random(seed)
    A = B = 0.0
    for i in range(N_PRIV):
        comun = rr_draw(rng, p1, p_tail)
        if i < n_difieren:
            A += rr_draw(rng, p1, p_tail)
            B += rr_draw(rng, p1 + delta_p1, p_tail)
        else:
            A += comun; B += comun
    return A / N_PRIV, B / N_PRIV

def resumen(nombre, n_dif, dp1):
    a = []; b = []; mx = []
    for s in range(SEEDS):
        x, y = simular(n_difieren=n_dif, delta_p1=dp1, seed=s)
        a.append(x); b.append(y); mx.append(max(x, y))
    print(f'{nombre:52s} E[A]={statistics.mean(a):.4f}  E[B]={statistics.mean(b):.4f}  '
          f'E[max]={statistics.mean(mx):.4f}  ganancia_de_elegir_dos={statistics.mean(mx)-statistics.mean(a):+.4f}')

print(f'privado simulado: {N_PRIV} moleculas, {SEEDS} repeticiones, base MRR calibrada')
print()
resumen('dos envios IDENTICOS', 0, 0.0)
resumen('difieren en 5 moleculas, B igual de bueno', 5, 0.0)
resumen('difieren en 25 moleculas, B igual de bueno', 25, 0.0)
resumen('difieren en 75 moleculas, B igual de bueno', 75, 0.0)
resumen('difieren en 275 (todo), B igual de bueno', 275, 0.0)
print()
resumen('difieren en 25, B algo PEOR (p1 -0.05)', 25, -0.05)
resumen('difieren en 75, B algo PEOR (p1 -0.05)', 75, -0.05)
resumen('difieren en 275, B algo PEOR (p1 -0.05)', 275, -0.05)
print()
resumen('difieren en 75, B bastante PEOR (p1 -0.10)', 75, -0.10)
resumen('difieren en 275, B bastante PEOR (p1 -0.10)', 275, -0.10)

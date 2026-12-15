"""Ronda 50: cuanto ruido tiene una diferencia de 0,003 en el publico con 19 cabezas distintas."""
import random, statistics
def sd_dif(n_total, n_difieren, p1=0.40, p_cola=0.45, reps=20000):
    difs=[]
    for s in range(reps):
        rng=random.Random(s)
        d=0.0
        for _ in range(n_difieren):
            # cada envio juega esa molecula de forma independiente
            def rr():
                if rng.random()<p1: return 1.0
                return 1.0/rng.randint(2,25) if rng.random()<p_cola else 0.0
            d += rr()-rr()
        difs.append(d/n_total)
    return statistics.pstdev(difs)
for n_total, nombre in [(125,'publico (~125 moleculas, supuesto)'), (275,'privado (~275)'), (357,'panel limpio (357)')]:
    for k in [19, 71, 125]:
        if k> n_total: continue
        print(f'{nombre:34s} {k:4d} cabezas distintas -> sd de la diferencia = {sd_dif(n_total,k):.4f}')
    print()

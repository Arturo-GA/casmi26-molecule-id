"""Ronda 40: comprar divergencia SIN arriesgar calidad.

Idea: dos finales que comparten la PRIMERA candidata de cada molecula no pueden perder las
moleculas que ya se aciertan en cabeza. Toda la divergencia se mete en los puestos 2..25, que solo
importan en las moleculas donde la cabeza falla. Se compara con la alternativa de divergir tambien
en cabeza (mas ganancia potencial, pero arriesga lo que ya funciona).

Modelo por molecula: p1 = acierta en el puesto 1; si no, p_cola = acierta en algun puesto 2..25 con
posicion uniforme. 275 moleculas de privado, 20000 repeticiones.
"""
import random, statistics

N, SEEDS = 275, 20000

def una(rng, p1, p_cola, cabeza_compartida, cola_compartida):
    """Devuelve (rr_A, rr_B) para una molecula."""
    acierta_cabeza = rng.random() < p1
    if cabeza_compartida:
        if acierta_cabeza: return 1.0, 1.0
    else:
        a1 = acierta_cabeza
        b1 = rng.random() < p1
        if a1 and b1: return 1.0, 1.0
        if a1 and not b1:
            return 1.0, (1.0/rng.randint(2,25) if rng.random() < p_cola else 0.0)
        if b1 and not a1:
            return (1.0/rng.randint(2,25) if rng.random() < p_cola else 0.0), 1.0
    # ninguno acierta en cabeza: se juega en la cola
    if cola_compartida:
        v = 1.0/rng.randint(2,25) if rng.random() < p_cola else 0.0
        return v, v
    va = 1.0/rng.randint(2,25) if rng.random() < p_cola else 0.0
    vb = 1.0/rng.randint(2,25) if rng.random() < p_cola else 0.0
    return va, vb

def corre(nombre, cabeza_compartida, cola_compartida, p1=0.40, p_cola=0.45):
    a=[];b=[];mx=[]
    for s in range(SEEDS):
        rng = random.Random(s)
        sa=sb=0.0
        for _ in range(N):
            x,y = una(rng,p1,p_cola,cabeza_compartida,cola_compartida)
            sa+=x; sb+=y
        a.append(sa/N); b.append(sb/N); mx.append(max(sa/N,sb/N))
    print(f'{nombre:56s} E[A]={statistics.mean(a):.4f} E[B]={statistics.mean(b):.4f} '
          f'E[max]={statistics.mean(mx):.4f} ganancia={statistics.mean(mx)-statistics.mean(a):+.4f}')

print(f'privado {N} moleculas, {SEEDS} repeticiones')
corre('dos finales identicos', True, True)
corre('misma cabeza, COLA divergente (2..25)', True, False)
corre('cabeza Y cola divergentes', False, False)

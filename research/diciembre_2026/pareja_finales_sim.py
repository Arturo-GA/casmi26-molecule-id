"""Version corregida: dos envios con la MISMA lista en una molecula dan el MISMO resultado.
Toda la diferencia de calidad vive en las cabezas que difieren."""
import random, statistics
N_PRIV, REPS, NDIF = 275, 20000, 19

def rr(rng, p1, pc=0.45):
    if rng.random() < p1: return 1.0
    return 1.0/rng.randint(2,25) if rng.random() < pc else 0.0

def run(q, dmrr_transfiere=0.010, dmrr_no=0.003):
    """A vs B: difieren en NDIF cabezas. La ventaja de B en MRR global se concentra ahi."""
    # diferencia por molecula que difiere, para producir dmrr global
    ab=[]; bb=[]
    for s in range(REPS):
        rng=random.Random(s)
        transfiere = rng.random()<q
        d = (dmrr_transfiere if transfiere else -dmrr_no)*N_PRIV/NDIF   # ventaja de B por cabeza distinta
        p1A = 0.40; p1B = min(0.99, max(0.0, 0.40 + d))
        comun = sum(rr(rng,0.40) for _ in range(N_PRIV-NDIF))
        a = comun + sum(rr(rng,p1A) for _ in range(NDIF))
        b = comun + sum(rr(rng,p1B) for _ in range(NDIF))
        # B' : misma calidad que B, pero otras NDIF cabezas distintas respecto de B
        comun2 = comun  # B y B' comparten casi todo
        bp = comun2 + sum(rr(rng,p1B) for _ in range(NDIF))
        ab.append(max(a,b)/N_PRIV); bb.append(max(b,bp)/N_PRIV)
    return statistics.mean(ab), statistics.mean(bb)

print(f'privado {N_PRIV}, {REPS} repeticiones, {NDIF} cabezas distintas')
print('la ventaja de B se concentra en esas cabezas; en el resto los dos envios dan lo mismo\n')
print(f'{"q":>5s} {"E[max] A+B":>12s} {"E[max] B+B\'":>12s} {"dif":>9s}')
for q in [0.0,0.3,0.5,0.7,0.9,1.0]:
    a,b = run(q)
    print(f'{q:5.1f} {a:12.4f} {b:12.4f} {b-a:+9.4f}')

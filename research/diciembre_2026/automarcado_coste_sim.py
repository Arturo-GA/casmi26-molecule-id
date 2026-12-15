"""Cuanto cuesta NO marcar los dos finales a mano: Kaggle elige por puntaje publico,
y el publico tiene sd 0,0231 (ronda 50). Con linajes correlacionados, la auto-eleccion
tiende a escoger dos envios casi iguales y tira el valor de la opcion."""
import random, statistics
NPRIV, NPUB, REPS = 275, 125, 6000
P1, PC = 0.40, 0.45
# inventario tipico: varios envios del linaje A casi identicos, y unos pocos de B
NA, NB = 12, 3
K_DENTRO = 3     # cabezas distintas entre dos envios del MISMO linaje
K_ENTRE  = 19    # cabezas distintas entre un envio de A y uno de B

def mrr(rng, n, p1=P1):
    t=0.0
    for _ in range(n):
        if rng.random()<p1: t+=1.0
        elif rng.random()<PC: t+=1.0/rng.randint(2,25)
    return t

def envio_privado(rng, comun_val, k):
    return (comun_val + mrr(rng, k))/NPRIV

def una_rep(s):
    rng=random.Random(s)
    # tronco comun a todos los envios (las cabezas que nadie cambia)
    base = mrr(rng, NPRIV-K_ENTRE)
    priv={}
    # linaje A: comparten casi todo; difieren entre si en K_DENTRO
    nucleoA = mrr(rng, K_ENTRE-K_DENTRO)
    for i in range(NA): priv[('A',i)] = (base+nucleoA+mrr(rng,K_DENTRO))/NPRIV
    nucleoB = mrr(rng, K_ENTRE-K_DENTRO)
    for i in range(NB): priv[('B',i)] = (base+nucleoB+mrr(rng,K_DENTRO))/NPRIV
    # publico: ruido independiente de sd 0,0231 alrededor de una calidad comun
    pub={k: 0.43 + rng.gauss(0,0.0231) for k in priv}
    auto = sorted(pub, key=lambda k:-pub[k])[:2]
    e_auto = max(priv[auto[0]], priv[auto[1]])
    e_mano = max(priv[('A',0)], priv[('B',0)])          # uno de cada linaje, a mano
    e_uno  = priv[('A',0)]
    mismo_linaje = auto[0][0]==auto[1][0]
    return e_auto, e_mano, e_uno, mismo_linaje

a=[];m=[];u=[];ml=0
for s in range(REPS):
    ea,em,eu,q = una_rep(s); a.append(ea); m.append(em); u.append(eu); ml+=q
print(f'inventario simulado: {NA} envios del linaje A y {NB} del linaje B')
print(f'k dentro del linaje {K_DENTRO}, k entre linajes {K_ENTRE}; publico sd 0,0231\n')
print(f'un solo envio                       E[privado] = {statistics.mean(u):.4f}')
print(f'auto-eleccion por puntaje publico   E[privado] = {statistics.mean(a):.4f}  ({statistics.mean(a)-statistics.mean(u):+.5f})')
print(f'marcar a mano uno de cada linaje    E[privado] = {statistics.mean(m):.4f}  ({statistics.mean(m)-statistics.mean(u):+.5f})')
print(f'\ncoste de no marcar = {statistics.mean(a)-statistics.mean(m):+.5f}')
print(f'la auto-eleccion escoge dos envios del MISMO linaje en {100*ml/REPS:.1f}% de los casos')

"""Probabilidad de medalla estando en el puesto 637 de 7299 con 0,532, bronce en el 729.
Modelo: el privado de cada equipo = su publico + ruido independiente de sd s.
Lo que decide es la DENSIDAD de equipos por punto de puntaje alrededor del corte."""
import random, statistics
NOS, CORTE, N = 637, 729, 7299
def sim(dens, s, reps=4000):
    """dens = equipos por 0,001 de puntaje alrededor de 0,532"""
    # equipos relevantes: los que pueden cruzarse con nosotros, +-4 sd
    ancho = 4*s
    m = int(dens*1000*2*ancho)             # equipos en la banda
    dentro=0
    for r in range(reps):
        rng=random.Random(r)
        # nosotros en el centro; los demas repartidos uniformemente en la banda
        nuestro = rng.gauss(0,s)
        # cuantos equipos de la banda nos superan
        mejores_fuera_banda = NOS-1 - m//2
        cnt = mejores_fuera_banda
        for i in range(m):
            pub = -ancho + 2*ancho*(i+0.5)/m
            if pub + rng.gauss(0,s) > nuestro: cnt+=1
        if cnt < CORTE: dentro+=1
    return dentro/reps
print('puesto 637 de 7299, bronce en el 729, margen de 92 puestos')
print(f'{"densidad (equipos/0,001)":26s} {"sd privado":>11s} {"P(medalla)":>11s}')
for dens in [20, 50, 100, 200]:
    for s in [0.005, 0.010, 0.020]:
        print(f'{dens:26d} {s:11.3f} {sim(dens,s):11.3f}')
